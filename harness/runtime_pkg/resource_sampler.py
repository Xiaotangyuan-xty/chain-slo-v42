"""Sample assigned-card and owned-process resources without sending signals."""
import csv
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import time


def main(case_path, output_path):
    case, output = Path(case_path), Path(output_path)
    protocol = json.loads((case / 'PROTOCOL.json').read_text())
    gpu = protocol['resources']['physical_gpu_index']
    uuid = protocol['resources']['gpu_uuid']
    if gpu not in (0, 1):
        raise ValueError('Unauthorized GPU')
    failure = None
    try:
        with (output / 'WINDOW_GPU_CPU_SAMPLES.jsonl').open('x') as stream:
            while not (output / 'CLIENT_CUTOFF_SNAPSHOT.json').exists() \
                    and not (output / 'CLIENT_DONE.json').exists():
                stamp = time.perf_counter()
                registry = json.loads((output / 'OWNED_PROCESSES.json').read_text())
                own = {row['pid'] for row in registry}
                processes = []
                for row in registry:
                    process = Path('/proc') / str(row['pid'])
                    try:
                        stat = (process / 'stat').read_text().rsplit(')', 1)[1].split()
                        if int(stat[19]) != row['startticks']:
                            raise RuntimeError('Owned registered process identity changed')
                        match = re.search(r'^Max open files\s+(\d+)\s+(\d+)',
                                          (process / 'limits').read_text(), re.M)
                        processes.append({'name': row['name'], 'pid': row['pid'],
                                          'user_ticks': int(stat[11]), 'system_ticks': int(stat[12]),
                                          'rss_pages': int(stat[21]),
                                          'open_fds': len(list((process / 'fd').iterdir())),
                                          'fd_soft_limit': int(match[1]) if match else None})
                    except FileNotFoundError:
                        pass
                info = subprocess.run(['nvidia-smi', '-i', str(gpu),
                                       '--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free',
                                       '--format=csv,noheader,nounits'],
                                      capture_output=True, text=True, timeout=5)
                apps_raw = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
                                           '--format=csv,noheader,nounits'],
                                          capture_output=True, text=True, timeout=5)
                apps = [{'gpu_uuid': row[0].strip(), 'pid': int(row[1].strip()),
                         'memory_MiB': row[2].strip(), 'own_registered': int(row[1].strip()) in own}
                        for row in csv.reader(io.StringIO(apps_raw.stdout))
                        if len(row) >= 3 and row[0].strip() == uuid and row[1].strip().isdigit()]
                stream.write(json.dumps({
                    'monotonic': stamp, 'GPU': gpu, 'gpu_uuid': uuid, 'gpu': info.stdout.strip(),
                    'gpu_query_returncode': info.returncode, 'processes': processes,
                    'coexistence_allowed': False, 'gpu_processes': apps,
                    'external_gpu_processes': [row for row in apps if not row['own_registered']],
                }) + '\n')
                stream.flush()
                time.sleep(5)
        (output / 'RESOURCE_SAMPLER_DONE.json').write_text(json.dumps({
            'gate': 'PASS', 'coexistence_allowed': False,
            'external_processes_not_signaled': True}, indent=2) + '\n')
    except BaseException as error:
        failure = repr(error)
        (output / 'RESOURCE_SAMPLER_FAILURE.json').write_text(json.dumps({
            'gate': 'FAIL', 'error': failure}, indent=2) + '\n')
        raise


if __name__ == '__main__':
    main(*sys.argv[1:3])
