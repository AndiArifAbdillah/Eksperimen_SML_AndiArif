from prometheus_client import start_http_server, Counter, Gauge, Histogram
import time, random

M1 = Counter('app_requests_total', 'Total Requests')
M2 = Counter('app_errors_total', 'Total Errors')
M3 = Gauge('app_memory_usage', 'Memory Usage MB')
M4 = Gauge('app_cpu_usage', 'CPU Usage Percent')
M5 = Gauge('app_active_users', 'Active Users')
M6 = Gauge('model_accuracy_rt', 'Realtime Accuracy')
M7 = Gauge('model_drift_score', 'Data Drift Score')
M8 = Histogram('app_latency_seconds', 'Response Time')
M9 = Gauge('business_sales_predicted', 'Predicted Sales')
M10 = Gauge('system_disk_io', 'Disk IO Ops')

def process():
    M1.inc()
    if random.random() < 0.05: M2.inc()
    M3.set(random.uniform(200, 1000))
    M4.set(random.uniform(10, 90))
    M5.set(random.randint(50, 500))
    M6.set(random.uniform(0.8, 0.99))
    M7.set(random.random())
    M9.set(random.uniform(1000, 5000))
    M10.set(random.uniform(10, 100))
    with M8.time():
        time.sleep(random.uniform(0.1, 0.3))

if __name__ == "__main__":
    start_http_server(8000)
    print("Prometheus Exporter Port 8000")
    while True:
        process()
