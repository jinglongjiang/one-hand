from abc import ABC, abstractmethod


class BaseCost(ABC):
    """Template class for all costs"""

    def __init__(self):
        pass

    @abstractmethod
    def cost(self, **kwargs):
        """
        raw cost regarding state, control, etc

        :return: shape (batch, horizon, )
        """

    @abstractmethod
    def gradient(self, **kwargs):
        """
        gradient regarding cost

        :return: shape (batch, horizon, ...)
        """

    @abstractmethod
    def hessian(self, **kwargs):
        """
        hessian regarding cost

        :return: shape (batch, horizon, ..., ...)
        """
