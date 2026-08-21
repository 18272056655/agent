def fibonacci(n: int) -> int:
    """返回斐波那契数列的第 n 项（n >= 0）。"""
    if n < 0:
        raise ValueError("n 必须 >= 0")
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


if __name__ == "__main__":
    for i in range(10):
        print(f"fibonacci({i}) = {fibonacci(i)}")
