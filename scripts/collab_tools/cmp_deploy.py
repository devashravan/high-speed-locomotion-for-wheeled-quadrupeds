"""Compare two deploy.yaml / agent.yaml pairs key by key (teacher vs student): what differs in observations, actions,
defaults, scales and the actor. Usage: cmp_deploy.py <teacher_params_dir> <student_params_dir>"""
import sys

import yaml


class L(yaml.SafeLoader):
    pass


L.add_constructor("tag:yaml.org,2002:python/tuple", lambda l, n: tuple(l.construct_sequence(n)))
L.add_multi_constructor("tag:yaml.org,2002:python/", lambda l, s, n: None)


def flat(d, p=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{p}{k}."))
    else:
        out[p[:-1]] = d
    return out


for name in ("deploy.yaml", "agent.yaml"):
    a = flat(yaml.load(open(f"{sys.argv[1]}/{name}"), Loader=L))
    b = flat(yaml.load(open(f"{sys.argv[2]}/{name}"), Loader=L))
    print(f"==== {name}: {len(a)} / {len(b)} keys")
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            print(f"  {k}: TEACHER {str(a.get(k))[:110]} | STUDENT {str(b.get(k))[:110]}")
