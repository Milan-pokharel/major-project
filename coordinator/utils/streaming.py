# coordinator/utils/streaming.py

CHUNK_SIZE = 1024 * 512  # 512 KB

def chunk_bytes(data: bytes):
    for i in range(0, len(data), CHUNK_SIZE):
        yield data[i:i + CHUNK_SIZE]
