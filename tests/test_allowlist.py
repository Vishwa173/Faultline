import pytest

from faultline.safety.allowlist import UnsafeCommand, validate


@pytest.mark.parametrize(
    "cmd",
    [
        "systemctl status sshd",
        "systemctl status sshd --no-pager",
        "journalctl -u webapp -n 50 --no-pager",
        "journalctl -u webapp -n50 -p err --since '1 hour ago'",
        "journalctl --no-pag -n 1",
        "df -h",
        "ip addr show",
        "stat /etc/fstab",
        "openssl x509 -in /etc/pki/tls/certs/a.crt -noout -dates",
        "dmesg -T --level=err",
        "rpm -q --qf '%{VERSION}' bash",
        "ss -tlnp",
        "ps -eo pid,comm,rss",
        "crontab -l",
        "findmnt /var",
    ],
)
def test_allowed(cmd):
    assert validate(cmd)


def test_returns_argv():
    assert validate("journalctl -u 'my unit' -n 5") == ["journalctl", "-u", "my unit", "-n", "5"]


@pytest.mark.parametrize(
    "cmd",
    [
        # Not on the allowlist, or a state-changing subcommand.
        "rm -rf /",
        "systemctl restart sshd",
        "systemctl stop firewalld",
        "ip link set eth0 down",
        "ip route add default via 1.2.3.4",
        "bash -c 'id'",
        "env rm -rf /",
        "find / -delete",
        "sudo systemctl status",
        "/usr/bin/systemctl status sshd",
        "systemctl --no-pager restart sshd",
        # Shell syntax.
        "df -h; rm -rf /",
        "df -h && reboot",
        "df -h || reboot",
        "ls $(rm -rf /)",
        "ls `id`",
        "ls > /tmp/x",
        "ls < /etc/passwd",
        "ls\nreboot",
        "ls\0",
        "ls \\\nreboot",
        # Denied flags, including bundled short flags.
        "dmesg -c",
        "dmesg -cT",
        "dmesg -Tc",
        "dmesg --clear",
        "journalctl -f",
        "journalctl -fu sshd",
        "journalctl --follow",
        "journalctl --vacuum-size=1M",
        "journalctl --vacuum-time=1s",
        "journalctl --update-catalog",
        "journalctl --cursor-file=/tmp/c",
        "openssl x509 -in a.crt -out /etc/shadow",
        "openssl x509 -in a.crt -engine evil",
        "ss -K dst 1.2.3.4",
        "ss -D /tmp/dump",
        "crontab -l -r",
        "findmnt --poll",
        "ausearch --checkpoint /tmp/c",
        # Abbreviated long options (getopt_long accepts unambiguous prefixes).
        "journalctl --fol",
        "journalctl --vacuum-s=1M",
        "dmesg --cle",
        # Remote and container targets.
        "systemctl status sshd -H root@example.com",
        "systemctl status sshd --host=example.com",
        "journalctl -M container",
        "timedatectl status -H example.com",
        # rpm can run shell commands through macros or --pipe.
        "rpm -q bash --pipe 'id'",
        "rpm -q -E '%(id)'",
        "rpm -q --eval='%(id)'",
        "rpm -qa --define 'x y'",
        # End-of-options marker and malformed input.
        "journalctl -- -f",
        "",
        "   ",
        "ls 'unterminated",
    ],
)
def test_rejected(cmd):
    with pytest.raises(UnsafeCommand):
        validate(cmd)


def test_pipe_rejection_names_the_command_to_run_alone():
    with pytest.raises(UnsafeCommand, match="Run 'findmnt -rn' on its own"):
        validate("findmnt -rn | grep /home")


@pytest.mark.parametrize("cmd", ["ls $(id) | head", "mount | grep /home", "| head"])
def test_pipe_hint_only_suggests_allowed_commands(cmd):
    with pytest.raises(UnsafeCommand) as info:
        validate(cmd)
    assert "on its own" not in str(info.value)


def test_rejection_message_lists_alternatives():
    with pytest.raises(UnsafeCommand, match="systemctl status"):
        validate("systemctl restart sshd")
