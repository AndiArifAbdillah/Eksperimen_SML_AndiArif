from prometheus_client import start_http_server, Counter, Gauge
import time, random
print("Service Running...")
REQ = Counter('request_total', 'Total Request')
start_http_server(8000)
while True:
    REQ.inc()
    time.sleep(1)
