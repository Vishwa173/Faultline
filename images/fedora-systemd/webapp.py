"""A minimal HTTP service whose configuration, files and unit can be broken on purpose.

This source appears in tracebacks the agent reads, so it must contain no hints about faults.
"""

import configparser
import http.server
import os
import sys

config = configparser.ConfigParser()
if not config.read("/etc/webapp/webapp.conf"):
    sys.exit("webapp: cannot read /etc/webapp/webapp.conf")
port = config.getint("server", "port")
data_dir = config.get("server", "data_dir")

marker = os.path.join(data_dir, "started")
with open(marker + ".tmp", "w") as f:
    f.write(f"{os.getpid()}\n")
os.replace(marker + ".tmp", marker)


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"webapp ok\n")


print(f"webapp: listening on port {port}", flush=True)
http.server.HTTPServer(("0.0.0.0", port), Handler).serve_forever()
