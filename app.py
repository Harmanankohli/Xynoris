import os
import subprocess
from http.server import HTTPServer, SimpleHTTPRequestHandler

port = int(os.environ.get("DATABRICKS_APP_PORT", 8000))
directory = "site"

if not os.path.exists(directory):
    print("Building site with mkdocs...")
    subprocess.run(["mkdocs", "build"], check=True)
    print("Site built successfully.")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=directory, **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "public, max-age=3600")
        super().end_headers()

    def do_GET(self):
        if not os.path.exists(os.path.join(directory, self.path.lstrip("/"))):
            if not self.path.endswith("/") and "." not in self.path.split("/")[-1]:
                self.path += "/"
        super().do_GET()


if __name__ == "__main__":
    server = HTTPServer(("0.0.0.0", port), Handler)
    print(f"Serving {directory}/ on port {port}")
    server.serve_forever()
