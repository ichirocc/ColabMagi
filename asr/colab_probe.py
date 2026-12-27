"""Colab を同時に何本開けるかの試し。何もせずに WAIT_S だけ待って、終わりの印を置く（asr/colab_runs/*.json の program）。"""
import os
import time

WAIT_S = 240

if __name__ == '__main__':
    print(f'🔎 {os.environ.get("ASR_SLOT")} が動いています', flush=True)
    time.sleep(WAIT_S)
    open('/content/asr_saved', 'w').close()
