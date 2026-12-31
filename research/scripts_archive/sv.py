exec(open('ls.py').read().split('P=[(')[0])
def one(s): return [x for x in ls(s+'surface-volumes/')[0]]
with ThreadPoolExecutor(8) as e: R=[x for r in e.map(one,ls('PHerc0139/segments/')[0]) for x in r]
N=[x for x in R if '9.362um' in x]; print(len(R),'native 9um:',len(N)); [print(x) for x in N]
