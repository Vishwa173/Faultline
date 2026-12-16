import pytest

from faultline.safety.redact import redact

KEY_BLOCK = (
    "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAA\n"
    "-----END OPENSSH PRIVATE KEY-----"
)


@pytest.mark.parametrize(
    ("text", "secret", "marker"),
    [
        ("DB_PASSWORD=hunter2", "hunter2", "[REDACTED:secret]"),
        ('password = "s3cr et"', "s3cr et", "[REDACTED:secret]"),
        ('{"api_key": "abc123xyz"}', "abc123xyz", "[REDACTED:secret]"),
        ("client_secret: zzzzzz", "zzzzzz", "[REDACTED:secret]"),
        ("AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE", "aws-access-key"),
        ("Authorization: Bearer abc.def.ghi", "abc.def.ghi", "[REDACTED:token]"),
        ("postgres://app:pa55w0rd@db:5432/x", "pa55w0rd", "[REDACTED:password]"),
        ("GH ghp_" + "a" * 36, "ghp_" + "a" * 36, "github-token"),
        ("key sk-ant-api03-" + "b" * 40, "b" * 40, "api-key"),
        ("root:$6$saltsalt$abcdefghijklmnopqrstuv:19000::", "abcdefghijklmnop", "password-hash"),
        (f"before\n{KEY_BLOCK}\nafter", "b3BlbnNzaC1rZXktdjEAAAAA", "private-key"),
        # A key block cut off by a byte limit is still removed.
        ("-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA", "MIIEpAIBAAKCAQEA", "private-key"),
    ],
)
def test_secrets_are_replaced_by_markers(text, secret, marker):
    redacted, count = redact(text)
    assert secret not in redacted
    assert marker in redacted
    assert count >= 1


@pytest.mark.parametrize(
    "text",
    [
        "PasswordAuthentication no",
        "Dec 16 sshd[1]: Failed password for root from 1.2.3.4 port 22",
        "pam_unix(sshd:auth): authentication failure; logname= uid=0",
        "ExecStart=/usr/bin/python3 /opt/webapp/webapp.py",
        "TokenBucket rate=10",
        "secret_file = ",
        "-rw-r--r--. 1 root root 3 started",
    ],
)
def test_ordinary_diagnostic_output_is_untouched(text):
    assert redact(text) == (text, 0)


def test_count_and_surrounding_text():
    redacted, count = redact("user=alice\npassword=x1y2z3\nport=5432")
    assert redacted == "user=alice\npassword=[REDACTED:secret]\nport=5432"
    assert count == 1


def test_redaction_is_idempotent():
    once, _ = redact("password=abc123 and AKIAIOSFODNN7EXAMPLE")
    assert redact(once) == (once, 0)
