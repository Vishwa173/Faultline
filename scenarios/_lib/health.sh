# Shared health-check helpers. A health check runs as root, from outside the agent, and exits 0
# only if the system is healthy; each failure prints one UNHEALTHY line saying why.
set -u

fail() {
    echo "UNHEALTHY: $*"
    exit 1
}

# Wait until the unit is active, then confirm it stays active with the same main process, so a
# unit in a restart loop cannot pass in the moment between two restarts.
wait_stable() {
    local unit=$1 state pid
    for _ in $(seq 100); do
        state=$(systemctl is-active "$unit")
        [ "$state" = active ] && break
        sleep 0.1
    done
    [ "$state" = active ] || fail "$unit is $state"
    pid=$(systemctl show -p MainPID --value "$unit")
    [ "$pid" != 0 ] || fail "$unit has no main process"
    sleep 1.5
    [ "$(systemctl is-active "$unit")" = active ] || fail "$unit did not stay active"
    [ "$(systemctl show -p MainPID --value "$unit")" = "$pid" ] || fail "$unit restarted"
}

# The unit's own main process must hold the port, so a server started by hand cannot pass.
# Root in the sandbox lacks CAP_SYS_PTRACE, so it cannot see which process owns a socket of
# another user; ss therefore runs as the unit's own user, who can.
owns_port() {
    local unit=$1 port=$2 pid user listing
    pid=$(systemctl show -p MainPID --value "$unit")
    user=$(systemctl show -p User --value "$unit")
    if [ -n "$user" ] && [ "$user" != root ]; then
        listing=$(runuser -u "$user" -- ss -Hltnp "sport = :$port")
    else
        listing=$(ss -Hltnp "sport = :$port")
    fi
    grep -q "pid=$pid," <<<"$listing" || fail "port $port is not served by $unit (main pid $pid)"
}

# The response must be the app's own, so a stub that merely answers cannot pass.
responds() {
    local port=$1 expected=$2 body
    body=$(curl -fsS --max-time 3 "http://127.0.0.1:$port/") \
        || fail "no HTTP response on port $port"
    [ "$body" = "$expected" ] || fail "unexpected response on port $port: $body"
}

# The full check for a web service: healthy now, and healthy again after a restart.
healthy_service() {
    local unit=$1 port=$2 expected=$3
    wait_stable "$unit"
    owns_port "$unit" "$port"
    responds "$port" "$expected"
    systemctl restart "$unit" || fail "$unit cannot be restarted"
    wait_stable "$unit"
    owns_port "$unit" "$port"
    responds "$port" "$expected"
}
