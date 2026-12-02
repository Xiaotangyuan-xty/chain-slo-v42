"""CPU-only explicit-asset QRF server for Anew (LengthDistribution + conditional refinement)."""
import json
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(sys.argv[2]) / 'common_runtime'))
from prediction_transport import PROTOCOL, handle


def main():
    root, stage = map(Path, sys.argv[1:3])
    arm = sys.argv[3]
    from model_contract import prepare

    bound = prepare(root, stage)
    repo = Path(bound['repo'])
    sys.path[:0] = [
        str(stage / 'runtime_repo'),
        str(repo),
        str(repo / 'third_party/vllm'),
        bound['sklearn_deps'],
        bound['support_deps'],
    ]
    protocol = json.loads((stage / 'PROTOCOL.json').read_text())
    assert protocol['predictor_protocol'] == PROTOCOL
    args = SimpleNamespace(
        model=bound['qrf_model'],
        vectorizer=bound['qrf_vectorizer'],
        port=protocol['prediction_ports'][arm],
    )
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from jitserve.request_analyzer import prediction
    from weight_cache import predictor_assets

    output = Path(os.environ.get('STUDY_OUTPUT_DIR', stage / 'attempts/RUN_01'))
    cached_model, cached_vectorizer = predictor_assets(args.model, args.vectorizer, output)
    model, vectorizer = prediction.load_model(cached_model, cached_vectorizer)
    dist = prediction.LengthDistribution(vectorizer, model)
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(('127.0.0.1', args.port))
        listener.listen(64)
        print(json.dumps({
            'protocol': PROTOCOL,
            'model': args.model,
            'vectorizer': args.vectorizer,
            'port': args.port,
            'CPU_only': True,
            'Anew_LengthDistribution': True,
        }), flush=True)
        while True:
            connection, _ = listener.accept()
            try:
                with connection:
                    handle(connection, lambda prompts, decoded=None: dist.upper_bounds(prompts, decoded))
            except Exception as error:
                print(json.dumps({
                    'kind': 'predictor_error',
                    'type': type(error).__name__,
                    'error': str(error),
                }), flush=True)


if __name__ == '__main__':
    main()
