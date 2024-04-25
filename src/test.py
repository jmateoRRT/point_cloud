import time

print("This message will be flushed immediately.", flush=True)
time.sleep(2)  # Pause execution for 2 seconds
print("This message may be delayed due to buffering.")