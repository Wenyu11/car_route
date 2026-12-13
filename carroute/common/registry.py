"""通用注册表：名字字符串 → 工厂（类或可调用对象）。"""


class Registry:
    def __init__(self, name):
        self.name = name
        self._items = {}

    def register(self, key, item=None):
        if item is None:
            return lambda obj: self.register(key, obj)
        self._items[key] = item
        return item

    def get(self, key):
        if key not in self._items:
            raise KeyError(
                f"{self.name}: 未注册的键 '{key}'（可选: {sorted(self._items)}）"
            )
        return self._items[key]

    def build(self, key, *args, **kwargs):
        return self.get(key)(*args, **kwargs)

    def keys(self):
        return list(self._items)

    def __contains__(self, key):
        return key in self._items
