Methods
=======

All methods take a :class:`gracetbox.GRACECollectionGrid` and a shapefile
delimiting the *source of interest*, and return the volume, height and
surface time series of the source with their uncertainties.

Leakage
-------

GRACE / GRACE-FO solutions must be filtered to reduce their noise (DDK
decorrelation, Lobe-Edge or Gaussian filters). Filtering spreads the signal
of a source over its surroundings (*outward leakage*) and brings the mass
variations of the surroundings into the source (*inward leakage*). Both bias
the mass balance of a source, especially a small one.

Unity synthetic signal
----------------------

The *unity synthetic signal* :math:`H_1` of a source is the fraction of each
grid cell covered by it: 1 inside the source, 0 outside, in between on its
edges (:func:`gracemb.utils.shapefile2fingerprint`; in the code it is called
the *fingerprint*). It is filtered with the same linear operator :math:`F` as
the GRACE / GRACE-FO solution (:func:`gracemb.utils.apply_sh_filter2fingerprint`):
conversion to spherical harmonics, DDK, Lobe-Edge or Gaussian filter,
truncation and back to the grid. The filtered unity synthetic signal
:math:`F(H_1)` simulates the outward leakage of the source. Cell areas are
computed in an equal-area projection (EPSG:6933 by default).

The filters are inferred from the processing history of the GRACE / GRACE-FO
solution (:func:`gracemb.utils.infer_filter_used`), or given explicitly.

MILLS
-----

:class:`gracemb.MILLSMethod` implements MILLS (MItigating Leakage through
Least-Squares), which corrects both outward and inward leakage using only the
geometry of the source and the filter applied to the solution.

The signal is modelled as a source of uniform amplitude
:math:`m_\mathrm{src}` over a uniform background :math:`m_\mathrm{bkg}`,
:math:`G = m_\mathrm{bkg}\,I + (m_\mathrm{src} - m_\mathrm{bkg})\,H_1`.
Since :math:`F` is linear and :math:`F(I) = I`, the filtered GRACE /
GRACE-FO observations are

.. math::

   G_\mathrm{obs} = a\,F(H_1) + b,

with the slope :math:`a = m_\mathrm{src} - m_\mathrm{bkg}`, the contrast
between the source and background amplitudes (outward leakage), and the
offset :math:`b = m_\mathrm{bkg}`, the background level (inward leakage).

For each month, :math:`a` and :math:`b` are estimated by weighted linear
least squares over the adjustment area, with weights from the GRACE /
GRACE-FO uncertainties (inverse variances of ``sigma_ewh``). The unfiltered
unity synthetic signal is then rescaled by :math:`m_\mathrm{src} = a + b`
and integrated over the source to give its mass balance.

Without offset (``add_background=False``), :math:`m_\mathrm{src} = a`: MILLS
then assumes no mass variations around the source and acts as a
time-dependent scaling factor.

Adjustment area
~~~~~~~~~~~~~~~

The adjustment area is set by ``buffer``: the source itself (``0``, the
default), the source enlarged by a buffer in km, or every cell where
:math:`F(H_1)` is defined (``None``). ``threshold`` further restricts it to
the cells where :math:`F(H_1)` exceeds a fraction of its maximum.

Several sources
~~~~~~~~~~~~~~~

A shapefile with several features is processed as several zones fitted in a
single regression, each with its own slope and offset; the result gives the
mass balance of each zone and of their sum.

Heterogeneous source
~~~~~~~~~~~~~~~~~~~~

When the mass variations are not uniform within the source, a unity spatial
pattern :math:`H_s` can replace :math:`H_1` (``heterogeneous_prior_raw_xr``).
The regression becomes

.. math::

   G_\mathrm{obs} = m_\mathrm{src}\,F(H_s) + m_\mathrm{bkg}\,(I - F(H_1)),

and the leakage-free signal is :math:`m_\mathrm{src}\,H_s`.

Heterogeneous patterns are only supported for single-zone sources: with a
multi-zone source, :meth:`~gracemb.MILLSMethod.compute` raises
:class:`NotImplementedError`. Compute each zone separately instead.

Direct integration
------------------

:class:`gracemb.IntegrationMethod` sums the equivalent water height over the
source (optionally enlarged by a buffer), weighted by the cell areas and by
the fraction of each cell covered by the source. It applies no leakage
correction.

Scaling factor
--------------

:class:`gracemb.ScalingFactorMethod` multiplies the integrated signal by a
time-independent scaling factor that restores the amplitude lost by
filtering. The factor is computed from :math:`H_1` and :math:`F(H_1)`,
either as the integral ratio (IR) of the unfiltered to the filtered signal
over the source (``sf_method="integration"``), or by least squares (LS)
between the unfiltered and filtered patterns (``sf_method="least square"``).
Scaling factors correct outward leakage only and assume that inward leakage
is negligible.

Uncertainties
-------------

The uncertainty of each month combines the formal errors of the fitted slope
and offset, their covariance and, optionally, the residual scatter of the
fit (``include_residual_variance``). It can be inflated to account for
GRACE / GRACE-FO errors correlated over the filter footprint
(``include_spatial_correlation``).

.. warning::

   Uncertainty estimation is under active development: treat
   ``sigma_volume`` and ``sigma_height`` as provisional.
