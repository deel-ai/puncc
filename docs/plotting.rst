🎨 Plotting
=============

To see which observations fall outside our prediction intervals, we can plot
the bounds alongside the true values. See the :doc:`scikit-learn tutorial <puncc_intro_sklearn>`
for the complete example.

.. figure:: assets/diabetes-intervals.png
   :alt: Test observations and prediction intervals for the diabetes dataset.
   :align: center

   Split conformal regression from the :doc:`Quickstart <getting_started>`.
   Circles fall inside the interval. Crosses fall outside it.

.. automodule:: deel.puncc.plotting
   :members:
