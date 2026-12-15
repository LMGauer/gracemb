"""Panel-based parameter forms for gracemb methods.

This is the only module in the package that depends on `panel`. It is not
imported by `gracemb/__init__.py`, so importing `gracemb` never requires
`panel` to be installed. Install the optional `gui` extra
(`pip install gracemb[gui]`) to use it.

A form built here is a plain display/input widget: it is pre-populated from
the method's own attributes, but editing it does not write back to the
method automatically. Reading the widget values back and calling the
method's `set_parameters()` is the caller's (the GUI application's)
responsibility.
"""
from multimethod import multimethod
import panel as pn

from .integration_method import IntegrationMethod
from .mills_method import MILLSMethod
from .scaling_factor_method import ScalingFactorMethod


@multimethod
def get_parameters_form(method: IntegrationMethod) -> pn.Column:
    """Build a Panel form showing the parameters of a method.

    The function dispatches on the type of ``method``: the form holds the
    ``add_background``, ``ddk_filter_level`` and ``le_ddk_filter_level``
    parameters for a :class:`~gracemb.MILLSMethod`, and is empty for an
    :class:`~gracemb.IntegrationMethod` or a
    :class:`~gracemb.ScalingFactorMethod`.

    Parameters
    ----------
    method : IntegrationMethod or ScalingFactorMethod or MILLSMethod
        Method whose current parameters pre-fill the form.

    Returns
    -------
    panel.Column
        The form.

    Notes
    -----
    The filter sliders range from 1 to 8 and default to 7 when the method has
    no filter level; they cannot express the absence of a Lobe-Edge filter.
    """
    return pn.Column()


@multimethod
def get_parameters_form(method: ScalingFactorMethod) -> pn.Column:
    """Build the parameter form of a :class:`~gracemb.ScalingFactorMethod`."""
    return pn.Column()


@multimethod
def get_parameters_form(method: MILLSMethod) -> pn.Column:
    """Build the parameter form of a :class:`~gracemb.MILLSMethod`."""
    p_add_background = pn.widgets.Checkbox(name='Add background', value=method.add_background)
    p_ddk_filter_level = pn.widgets.IntSlider(name='DDK filter level', start=1, end=8, value=method.ddk_filter_level or 7, step=1)
    p_le_ddk_filter_level = pn.widgets.IntSlider(name='LE DDK filter level', start=1, end=8, value=method.le_ddk_filter_level or 7, step=1)

    return pn.Column(p_add_background, p_ddk_filter_level, p_le_ddk_filter_level, min_height=1000, align=('start', 'start'))
