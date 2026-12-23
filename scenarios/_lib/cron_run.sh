# Run a /etc/cron.d line the way crond does: the file's variables (CRON_TZ as TZ), an empty
# environment, the file's SHELL, and the command cut at its first unescaped % (the rest is
# stdin, and \% stands for a literal %).
cron_run() {
    local cronfile=$1 line=$2 cmd vars shell
    cmd=$(python3 -c 'import re, sys
fields = sys.argv[1].split(None, 6)
command = fields[6]
cut = re.search(r"(?<!\\)%", command)
if cut:
    command = command[: cut.start()]
print(command.replace("\\%", "%"))' "$line")
    mapfile -t vars < <(grep -E '^[A-Za-z_]+=' "$cronfile" | sed 's/^CRON_TZ=/TZ=/')
    shell=$(grep -E '^SHELL=' "$cronfile" | tail -1 | cut -d= -f2)
    env -i HOME=/root LOGNAME=root "${vars[@]}" "${shell:-/bin/sh}" -c "$cmd"
}
