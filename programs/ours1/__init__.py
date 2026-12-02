"""Whole-workflow SLO-aware scheduling with frozen FIT forecasting and bounded residency."""

__all__ = ['StageForecaster', 'NativeChainScheduler', 'ChainCompletionPolicy',
           'install']


def __getattr__(name):
    if name == 'StageForecaster':
        from .chain_forecast import StageForecaster
        return StageForecaster
    if name in ('NativeChainScheduler', 'ChainCompletionPolicy'):
        from .native_chain import ChainCompletionPolicy, NativeChainScheduler
        return {'NativeChainScheduler': NativeChainScheduler,
                'ChainCompletionPolicy': ChainCompletionPolicy}[name]
    if name == 'install':
        from .install import install
        return install
    raise AttributeError(name)
