class Policy:
    def __init__(self):
        """
        Base class for all policies
        """
        pass

    def configure(self, config: dict):
        raise NotImplementedError()

    def predict(self, **kwargs):
        raise NotImplementedError()
