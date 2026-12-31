import cProfile,pstats,sys,runpy
sys.argv=['grow2.py','1447_0Ns','9','20250521151220','PHerc1447','130','160']
import numpy as np; s=np.savez_compressed; np.savez_compressed=lambda *a,**k:None
p=cProfile.Profile(); p.enable(); runpy.run_path('grow2.py',run_name='__main__'); p.disable(); pstats.Stats(p).sort_stats('tottime').print_stats(14)
