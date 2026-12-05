'''
Abstract base class for pre and post processing
'''
from abc import ABC, abstractmethod


class BasePP(ABC):
    """
        Base class that every preprocessing inherits from.
    """

    def __init__(self, returns = 'img'):
        """
            Params:
                returns (str | list[str]): output(s) to return
        """
        self.returns = returns

    @abstractmethod
    def forward(self, x):
        """
            Applies the filter to the input image.

            Params:
                x (np.ndarray): input image

            Returns:
                dict: all outputs of the filter
        """
        pass

    def __call__(self, x):
        """
            Runs forward and returns only the outputs selected in returns.

            Params:
                x (np.ndarray): input image

            Returns:
                np.ndarray | list[np.ndarray]: selected output(s)
        """
        out = self.forward(x)

        # A single output
        if isinstance(self.returns, str):
            return out[self.returns]

        # Several outputs, in the given order
        return [out[k] for k in self.returns]
