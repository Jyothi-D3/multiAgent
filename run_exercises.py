"""
Run all Day 7 exercises in order.

Usage:
    python3 run_exercises.py          # all exercises
    python3 run_exercises.py 1        # just exercise 1
    python3 run_exercises.py 3 4 5    # exercises 3, 4, 5
"""
import sys
import warnings
warnings.filterwarnings("ignore")


def run(n: int):
    print(f"\n{'#' * 60}")
    print(f"# EXERCISE {n}")
    print(f"{'#' * 60}")

    if n == 1:
        from multi_agent.exercise1_pattern_design import DESIGN
        import multi_agent.exercise1_pattern_design as ex1
        exec(open("multi_agent/exercise1_pattern_design.py").read())

    elif n == 2:
        import multi_agent.exercise2_shared_state as ex2
        exec(open("multi_agent/exercise2_shared_state.py").read())

    elif n == 3:
        import runpy
        runpy.run_path("multi_agent/exercise3_two_agent_handoff.py", run_name="__main__")

    elif n == 4:
        import runpy
        runpy.run_path("multi_agent/exercise4_verifier.py", run_name="__main__")

    elif n == 5:
        import runpy
        runpy.run_path("multi_agent/exercise5_boundary_validation.py", run_name="__main__")


if __name__ == "__main__":
    nums = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [1, 2, 3, 4, 5]
    for n in nums:
        run(n)
    print("\n\n✅ All requested exercises complete.")
