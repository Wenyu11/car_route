"""无 pytest 依赖的测试运行器。

用法: python -m tests.run_all   （在项目根目录下执行）
"""
import importlib
import sys
import traceback

MODULES = ["test_cone_stream", "test_trajectory", "test_placement", "test_pipeline", "test_four_wheel",
           "test_extensions"]


def main():
    total = passed = 0
    for m in MODULES:
        mod = importlib.import_module("tests." + m)
        fns = [n for n in dir(mod) if n.startswith("test_") and callable(getattr(mod, n))]
        for n in fns:
            total += 1
            fn = getattr(mod, n)
            try:
                fn()
                passed += 1
                print(f"PASS  {m}.{n}")
            except Exception:
                print(f"FAIL  {m}.{n}")
                traceback.print_exc()
    print(f"\n{passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
