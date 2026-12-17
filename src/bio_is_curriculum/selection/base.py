"""Base para metodos de redução"""
import warnings
from abc import ABCMeta, abstractmethod

from sklearn.base import BaseEstimator


class InstanceReductionWarning(UserWarning):
    pass


warnings.simplefilter("always", InstanceReductionWarning)


class InstanceSelectionBase(BaseEstimator, metaclass=ABCMeta):
    @abstractmethod
    def __init__(self):
        pass


class InstanceSelectionMixin(InstanceSelectionBase):
    """Mixin class for all instance reduction techniques"""

    def select_data(self, X, y):
        """
        Procedimento para redução dos dados.
        # Entrada X e y
        # X =
        # y =
        """
        pass

    def fit(self, X, y, groups=None):
        """Call reduce data procedure.

        ``groups`` (optional, one id per row) reaches the weak classifier's
        internal cross-validation so duplicated rows never straddle its folds;
        None keeps the original ungrouped split.
        """
        self.X = X
        self.y = y
        self.cv_groups_ = groups

        self.select_data(X, y)

        return self
