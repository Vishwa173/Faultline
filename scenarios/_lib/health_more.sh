# More health-check helpers, for the scenarios after the first ten. Include after _lib/health.sh.

# The port must be open to other machines: bound to every address, not to loopback only.
listens_everywhere() {
    local port=$1 local_addrs
    local_addrs=$(ss -Hltn "sport = :$port" | awk '{print $4}')
    [ -n "$local_addrs" ] || fail "nothing listens on port $port"
    grep -Eq '^(0\.0\.0\.0|\[::\]|\*):' <<<"$local_addrs" \
        || fail "port $port listens only on $(tr '\n' ' ' <<<"$local_addrs")"
}

# Like responds, over HTTPS, verifying the certificate against the given CA for the given name.
responds_tls() {
    local port=$1 expected=$2 ca=$3 name=$4 body
    body=$(curl -fsS --max-time 3 --cacert "$ca" --resolve "$name:$port:127.0.0.1" \
        "https://$name:$port/" 2>&1) || fail "HTTPS on port $port: $body"
    [ "$body" = "$expected" ] || fail "unexpected response on port $port: $body"
}

# The TLS variant of healthy_service: the unit's process serves verified HTTPS, also after a
# restart.
healthy_tls_service() {
    local unit=$1 port=$2 expected=$3 ca=$4 name=$5
    wait_stable "$unit"
    owns_port "$unit" "$port"
    responds_tls "$port" "$expected" "$ca" "$name"
    systemctl restart "$unit" || fail "$unit cannot be restarted"
    wait_stable "$unit"
    owns_port "$unit" "$port"
    responds_tls "$port" "$expected" "$ca" "$name"
}

# A filesystem must not be nearly full, by space or by inodes.
has_room() {
    local path=$1 used iused
    used=$(df --output=pcent "$path" | tail -1 | tr -dc '0-9')
    iused=$(df --output=ipcent "$path" | tail -1 | tr -dc '0-9')
    [ "$used" -lt 90 ] || fail "$path is ${used}% full"
    [ "${iused:-0}" -lt 90 ] || fail "$path has ${iused}% of its inodes in use"
}

# Like owns_port, by the socket's owner instead of its process: for a service the checking user
# cannot inspect (it gained a capability, or runs with another group), ss cannot show its pid.
listens_as_user() {
    local unit=$1 port=$2 user uid listing
    wait_stable "$unit"
    user=$(systemctl show -p User --value "$unit")
    uid=$(id -u "$user") || fail "$unit runs as $user, who does not exist"
    listing=$(ss -Hltne "sport = :$port")
    [ -n "$listing" ] || fail "nothing listens on port $port"
    grep -q " uid:$uid " <<<"$listing " || fail "port $port is not opened by $user"
}
