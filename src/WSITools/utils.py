from functools import wraps
import tracemalloc
from timeit import default_timer as timer
    
def memory(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        print(f' => {func.__name__}     ', end='\r')
        tracemalloc.start()
        out = func(*args, **kwargs)
        _, m = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        outstr = f'memory used {m/2**30:.2f}GiB          '
        if not hasattr(func, '__wrapped__'):
            print(f' => {func.__name__}:     \n    - {outstr}')
        else:
            print(f'    - {outstr}')
        return out
    return wrapper

def time(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        print(f' => {func.__name__}', end='\r')
        start = timer()
        out = func(*args, **kwargs)
        end = timer()
        t = end-start
        outstr = f'time elapsed {int(t//60)}m {int(t%60)}s          '
        if not hasattr(func, '__wrapped__'):
            print(f' => {func.__name__}:    \n    - {outstr}')
        else:
            print(f'    - {outstr}')
        return out
    return wrapper