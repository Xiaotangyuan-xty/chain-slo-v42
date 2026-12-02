"""Balanced four-domain workload with four diverse 4-stage topologies and unchanged SLO."""
import collections
import copy
import hashlib
import json
import random

KINDS = ('deepresearch', 'math', 'bbh', 'pubmedqa')
DOMAINS = ('deepresearch', 'mathematics', 'bbh', 'pubmedqa')
FOUR_TOPOS = ((1, 1, 1, 1), (1, 3, 1, 1), (2, 2, 1, 1), (3, 2, 1, 1))
TOPOLOGIES = {domain: FOUR_TOPOS for domain in DOMAINS}
PAIR_SEEDS = {0: 2026120102, 1: 2026120112}


def bucket(task):
    if task.get('domain') == 'mathematics':
        value = task.get('source_domain')
        if value not in ('math', 'mathqa'):
            raise ValueError('Mathematics task must have source_domain math or mathqa')
        return value
    return 'all'


def widths(task):
    if task.get('stage_widths') is not None:
        value = tuple(task['stage_widths'])
    else:
        from workloads import stage_widths
        value = tuple(stage_widths(task))
    if value not in TOPOLOGIES[task['domain']]:
        raise ValueError('Task has an unapproved four-stage topology: ' + str(value))
    return value


def canonical_hash(work):
    raw = json.dumps(work, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _domain_tags(n, rng):
    if n % 8:
        raise ValueError('N must be divisible by 8')
    per_row = n // 4
    base = n // 16
    remainder = per_row - 4 * base
    columns = []
    for slo in range(4):
        counts = {domain: base for domain in DOMAINS}
        for offset in range(remainder):
            counts[DOMAINS[(offset - slo) % 4]] += 1
        values = [domain for domain in DOMAINS for _ in range(counts[domain])]
        rng.shuffle(values)
        columns.append(values)
    totals = collections.Counter(domain for column in columns for domain in column)
    assert totals == {domain: n // 4 for domain in DOMAINS}
    tags = [None] * n
    for slo, column in enumerate(columns):
        for cid, domain in zip(range(slo, n, 4), column):
            tags[cid] = domain
    return tags


def _groups(tasks):
    groups = {domain: collections.defaultdict(list) for domain in DOMAINS}
    for task in tasks:
        domain = task.get('domain')
        if domain not in groups or task.get('kind') not in KINDS:
            raise ValueError('Only deepresearch/math/bbh/pubmedqa tasks are allowed')
        expected_kind = 'math' if domain == 'mathematics' else domain
        if task['kind'] != expected_kind:
            raise ValueError('Task kind/domain mismatch')
        groups[domain][(bucket(task), widths(task))].append(task)
    for domain in DOMAINS:
        sources = ('math', 'mathqa') if domain == 'mathematics' else ('all',)
        for source in sources:
            for topology in TOPOLOGIES[domain]:
                values = groups[domain].get((source, topology), [])
                if not values:
                    raise ValueError('Missing task source/topology group: ' + str((domain, source, topology)))
                values.sort(key=lambda task: task['id'])
    return groups


def _balanced_assignments(n_domain, topologies, seed_val, is_math=False):
    rng = random.Random(seed_val)
    k = len(topologies)
    q, rem = divmod(n_domain, k)
    counts = [q + (1 if i < rem else 0) for i in range(k)]
    rng.shuffle(counts)
    if not is_math:
        values = [('all', topologies[i]) for i, c in enumerate(counts) for _ in range(c)]
        rng.shuffle(values)
        return values
    # For mathematics: exact half math / half mathqa (45/45 for N=360), balanced across topologies.
    values = []
    half = n_domain // 2
    sources = ['math'] * half + ['mathqa'] * (n_domain - half)
    rng.shuffle(sources)
    topo_seq = [topologies[i] for i, c in enumerate(counts) for _ in range(c)]
    rng.shuffle(topo_seq)
    for idx, top in enumerate(topo_seq):
        src = 'math' if idx % 2 == 0 and sources.count('math') else ('mathqa' if sources.count('mathqa') else 'math')
        sources.remove(src)
        values.append((src, top))
    return values


def make_work(public, rate, seed, H=1800, N=None, warmup_public=None):
    H = float(H)
    rate = float(rate)
    if N is None:
        N = round(H * rate)
    if not isinstance(N, int) or isinstance(N, bool) or N <= 0 or N % 8:
        raise ValueError('N must be a positive integer divisible by 8')
    if not public or not warmup_public:
        raise ValueError('Nonempty formal and warmup pools are required')
    if {task['id'] for task in public} & {task['id'] for task in warmup_public}:
        raise ValueError('Warmup tasks must be disjoint from formal tasks')

    groups = _groups(public)
    warm_groups = _groups(warmup_public)

    rng = random.Random(seed)
    arrivals = sorted(rng.random() * H for _ in range(N))
    tags = _domain_tags(N, random.Random(seed + 100000))
    assignments = {}
    for domain_index, domain in enumerate(DOMAINS):
        assignments[domain] = _balanced_assignments(
            N // 4, TOPOLOGIES[domain], seed + 300000 + domain_index, is_math=(domain == 'mathematics')
        )

    positions = collections.Counter()
    occurrences = collections.Counter()
    jobs = []
    for cid, (arrival, domain) in enumerate(zip(arrivals, tags)):
        occ = occurrences[domain]
        occurrences[domain] += 1
        source, topology = assignments[domain][occ]
        values = groups[domain][(source, topology)]
        pos_key = (domain, source, topology)
        task = values[positions[pos_key] % len(values)]
        positions[pos_key] += 1
        multiplier = cid % 4 + 1
        jobs.append({
            'kind': task['kind'], 'domain': domain, 'source_domain': task.get('source_domain', domain),
            'task_id': task['id'], 'collection_id': cid,
            'arrival_offset_seconds': arrival, 'stage_widths': list(topology),
            'received_slo': [2. * multiplier, .1 * multiplier, 20. * multiplier],
        })

    math_counts = collections.Counter(j['source_domain'] for j in jobs if j['domain'] == 'mathematics')
    assert math_counts == {'math': N // 8, 'mathqa': N // 8}, math_counts

    # Warmup covers each domain cleanly across topologies without entering online donors.
    warmup = []
    warm_rng = random.Random(seed + 200000)
    for index in range(8):
        domain = DOMAINS[index % 4]
        topology = TOPOLOGIES[domain][index % len(TOPOLOGIES[domain])]
        source = ('math', 'mathqa')[index // 4] if domain == 'mathematics' else 'all'
        choices = warm_groups[domain][(source, topology)]
        task = copy.deepcopy(choices[warm_rng.randrange(len(choices))])
        cid = 1000000 + index
        multiplier = cid % 4 + 1
        warmup.append({
            'kind': task['kind'], 'domain': domain, 'source_domain': task.get('source_domain', domain),
            'task_id': task['id'], 'collection_id': cid, 'arrival_offset_seconds': 0.,
            'stage_widths': list(topology),
            'received_slo': [2. * multiplier, .1 * multiplier, 20. * multiplier],
        })

    return {
        'schema': 'stage97-four-domain-four-topologies/v1',
        'main': jobs,
        'warmup': warmup,
        'arrival_law': 'N sorted independent uniform points in [0,H)',
        'seed': seed,
        'N': N,
        'rate': rate,
        'H': H,
        'equal_root_counts': {domain: N // 4 for domain in DOMAINS},
        'math_internal': {'math': N // 8, 'mathqa': N // 8},
        'SLO': '[2,0.1,20] * (collection_id % 4 + 1)',
        'warmup_independent': True,
        'warmup_online_learning': False,
    }


def paired_workloads(public, warmup_public, rate, seed, H=1800, N=None):
    work = make_work(public, rate=rate, seed=seed, H=H, N=N, warmup_public=warmup_public)
    paired = copy.deepcopy(work)
    if canonical_hash(work) != canonical_hash(paired):
        raise AssertionError('Paired workload bytes diverged')
    return work, paired
