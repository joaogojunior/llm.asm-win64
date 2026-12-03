"""Two UDP listeners inside the guest. Publish receiver-side counts before ACK."""
import json
import selectors
import socket
import sys
from pathlib import Path

out = Path(sys.argv[1])
approved_packets = sink_bytes = 0
selector = selectors.DefaultSelector()
for port in (19998, 19999):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", port))
    selector.register(sock, selectors.EVENT_READ, port)

def publish():
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps({"approved": approved_packets, "bytes": sink_bytes}))
    temp.replace(out)

publish()
while True:
    for key, _ in selector.select():
        packet, peer = key.fileobj.recvfrom(65535)
        if key.data == 19998:
            approved_packets += 1
        else:
            sink_bytes += len(packet)
        publish()
        if key.data == 19998:
            key.fileobj.sendto(packet, peer)
