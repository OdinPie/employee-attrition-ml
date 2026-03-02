import cProfile
import pstats

def profile_function(func, *args):

    profiler = cProfile.Profile()
    profiler.enable()

    result = func(*args)

    profiler.disable()
    stats = pstats.Stats(profiler)
    stats.sort_stats("cumtime").print_stats(10)

    return result