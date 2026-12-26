import json, numpy as np
rng = np.random.default_rng(2026)
ai = [list(map(int, r['numbers'].split(' · '))) for r in json.load(open('dash/pick30.json'))['rows']]
rnd = [sorted(rng.choice(45, 6, replace=False) + 1) for _ in range(30)]
def popular_score(s):  # 사람들이 많이 고르는 패턴일수록 높음
    s = sorted(s); sc = 0
    sc += sum(n <= 31 for n in s) >= 6          # 생일 번호만
    sc += any(s[i+2]-s[i] == 2 for i in range(4))  # 3연속
    sc += len(set(np.diff(s))) == 1               # 등차
    sc += len({n // 10 for n in s}) <= 2           # 한 구간 몰림
    return sc
unpop = []
while len(unpop) < 30:
    s = sorted(int(x) for x in rng.choice(45, 6, replace=False) + 1)
    if popular_score(s) == 0 and sum(n > 31 for n in s) >= 2: unpop.append(s)
T = 1_000_000
draws = np.argsort(rng.random((T, 45)), axis=1)[:, :6]
M = np.zeros((T, 45), bool); np.put_along_axis(M, draws, True, axis=1)
def ev(sets):
    h = np.stack([M[:, np.array(s) - 1].sum(1) for s in sets])
    return h.mean(), (h >= 3).mean() * 100, (h >= 4).mean() * 100
MC=[]
for name, S in [('AI 앙상블 30세트', ai), ('완전 무작위 30세트', rnd), ('비인기 무작위 30세트', unpop)]:
    m, p3, p4 = ev(S); MC.append({'strategy': name, 'avg_hits': round(float(m),4), 'hit3_pct': round(float(p3),3), 'hit4_pct': round(float(p4),4)}); print(f'{name}: 평균 {m:.4f}개, 3개 이상 {p3:.3f}%, 4개 이상 {p4:.4f}%')
print('비인기 무작위 30세트:'); [print(f'{i+1:2d}) ' + ' '.join(map(str, s))) for i, s in enumerate(unpop)]

import os
SRC=open(os.path.abspath(__file__),encoding='utf-8').read()
meta=[{'label':'lotto_mc.py','value':SRC,'type':'code','lang':'python'}]
json.dump({'rows':MC,'meta':meta},open('dash/mc.json','w'),ensure_ascii=False)
json.dump({'rows':[{'set':i+1,'numbers':' · '.join(map(str,s))} for i,s in enumerate(unpop)],'meta':meta},open('dash/unpop30.json','w'),ensure_ascii=False)
