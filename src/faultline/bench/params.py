"""Parameter choices shared by scenario generators, so templates vary in the same ways.

Names and ports here never collide with the image's own ``webapp`` (port 8080) or with the noise
library (its service names and ports 9100-9199).
"""

import random

from faultline.bench.noise import NOISE_PORTS, NOISE_SERVICES

SERVICES = {
    "billing-api": "Billing API",
    "metrics-agent": "Metrics collection agent",
    "inventory": "Inventory service",
    "notifier": "Notification dispatcher",
    "auth-proxy": "Authentication proxy",
    "orders": "Order intake service",
    "catalog": "Product catalog",
    "ledger": "Ledger service",
}
PORTS = (3000, 5000, 8000, 8081, 8443, 9090)
APP_DIRS = ("/opt/{service}", "/srv/{service}", "/usr/local/lib/{service}")

assert not set(SERVICES) & set(NOISE_SERVICES) and "webapp" not in SERVICES
assert not set(PORTS) & set(NOISE_PORTS) and 8080 not in PORTS


def web_service(rng: random.Random) -> dict[str, str | int]:
    """The parameters of the small HTTP service most templates break."""
    service = rng.choice(sorted(SERVICES))
    return {
        "service": service,
        "description": SERVICES[service],
        "port": rng.choice(PORTS),
        "app_dir": rng.choice(APP_DIRS).format(service=service),
    }


def misspell(word: str, rng: random.Random) -> str:
    """A plausible typo of ``word``: a dropped or doubled letter, or two letters swapped."""
    while True:
        kind = rng.choice(("drop", "swap", "double"))
        i = rng.randrange(1, len(word) - 1)
        if kind == "drop":
            typo = word[:i] + word[i + 1 :]
        elif kind == "swap":
            typo = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
        else:
            typo = word[:i] + word[i] + word[i:]
        # Swapping two equal letters, or around a separator, would not be a visible typo.
        if typo != word and "--" not in typo and not typo.endswith("-"):
            return typo


UPSTREAMS = {
    "db": ("Database", 5432),
    "queue": ("Message queue", 5672),
    "cache": ("Cache server", 6379),
    "vault": ("Secrets store", 8200),
}
DOMAINS = ("corp.internal", "prod.example.net", "svc.lan")
DNS_SERVICES = ("site-dns", "dns-cache", "resolver")


def site_dns(rng: random.Random) -> dict[str, str | int]:
    """A site DNS server and the upstream host a service resolves through it, on loopback
    addresses (the sandbox has no other network)."""
    upstream = rng.choice(sorted(UPSTREAMS))
    domain = rng.choice(DOMAINS)
    # Two-digit last octets, so that no address is a prefix of another in substring matching.
    dns_ip, upstream_ip, other_ip = rng.sample([f"127.0.0.{n}" for n in range(10, 100)], 3)
    return {
        "domain": domain,
        "dns_service": rng.choice(DNS_SERVICES),
        "dns_ip": dns_ip,
        "upstream": upstream,
        "upstream_host": f"{upstream}.{domain}",
        "upstream_ip": upstream_ip,
        "upstream_port": UPSTREAMS[upstream][1],
        "upstream_description": UPSTREAMS[upstream][0],
        # A loopback address where nothing answers: a dead nameserver, a stale host entry.
        "other_ip": other_ip,
    }


ORGS = ("Acme", "Northwind", "Globex", "Initech")
PROBES = ("uptime-probe", "synthetic-check", "health-poller")


def tls_service(rng: random.Random) -> dict[str, str | int]:
    """A web service that serves HTTPS with a certificate from an internal CA."""
    params = web_service(rng)
    service = params["service"]
    org = rng.choice(ORGS)
    return params | {
        "tls": 1,
        "org": org,
        "tls_name": f"{service}.{org.lower()}.internal",
        "ca_dir": f"/etc/pki/{org.lower()}-ca",
        "cert_path": f"/etc/pki/tls/certs/{service}.crt",
        "key_path": f"/etc/pki/tls/private/{service}.key",
        "probe": rng.choice(PROBES),
    }
