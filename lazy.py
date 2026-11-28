class Lazy:
    def __init__(self, init):
        self._initialiser = init
        
        def first_getattr(self, attr):
            self._data = self._initialiser()

            def new_getattr(self, attr):
                if hasattr(self._data, attr):
                    return getattr(self._data, attr)
                return self._data.__getattr__(attr)

            self._i_getattr = new_getattr

            return new_getattr(self, attr)
        self._i_getattr = first_getattr

    def __getattr__(self, attr):
        return self._i_getattr(self, attr)
