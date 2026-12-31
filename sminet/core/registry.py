"""條號登錄：讓規範條號與程式物件可以自動比對。

以@spec("G-01")標記的函式或類別，即為README中該條號的實作。驗證程式據此檢查兩邊的條號集合相等。
"""
REGISTRY: dict[str, list[str]] = {}      # {條號: [程式物件的完整名稱]}


def spec(*ids):
    """標記一個物件所實作的條號；不改變物件本身的行為。"""
    def deco(obj):
        for i in ids:
            REGISTRY.setdefault(i, []).append(f"{obj.__module__}.{obj.__qualname__}")
        return obj
    return deco
