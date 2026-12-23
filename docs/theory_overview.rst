.. _theory_overview:

📚 Theory overview
===================

Uncertainty Quantification
--------------------------

In machine learning, we build predictive models from experience,
by choosing the right approach for the right problem, and from the accessible
data, via algorithms. Despite our best efforts, we can encounter some
underlying uncertainty that could stem from various sources or causes.

Typically, uncertainty in the machine learning process can be categorized into two types:
    - Aleatoric uncertainty, also known as statistical uncertainty, which is *irreducible* as due to the intrinsic randomness of the phenomenon being modeled
    - Epistemic uncertainty, also known as systematic uncertainty, which is *reducible* through additional information, e.g. via more data or better models

Depending on the application fields of machine learning models, uncertainty can have major impacts on performance and/or safety.

Conformal Prediction
--------------------

Conformal Prediction (CP) is a set of methods to estimate uncertainty
by constructing **valid** *prediction sets*,
i.e. prediction sets with a probabilistic guarantee
of marginal coverage.

The following three features make CP methods particularly attractive:

- *Distribution-free*. CP methods can be applied regardless of the underlying data-generating distribution.
- *Model-agnostic*. CP works with any ML model, even with black-box models where we only have access to the outputs of the model.
- *Non-asymptotic*. CP methods provide finite-sample probabilistic guarantees, that is, the guarantees hold without the need to assume that the number of available data grows to infinity.

Given an error rate (or significance level) :math:`\alpha \in (0,1)`, set by the user, a set of exchangeable (or more simply i.i.d.)
train data :math:`\{ (X_i, Y_i) \}_{i=1}^{n}` and a test point
:math:`(X_{new}, Y_{new})`,
all of which are generated from the same joint distribution :math:`\mathbb{P}_{XY}`,
a conformal prediction procedure uses the training data
to build prediction sets :math:`\widehat{C}_{\alpha}(\cdot)` so that:

.. math::
    :label: marginal-coverage

    \mathbb{P} \Big\{ Y_{new} \in \widehat{C}_{\alpha}\left(X_{new}\right) \Big\} \geq 1 - \alpha.


Over many calibration and test sets, :math:`\widehat{C}_{\alpha}(X_{new})` will contain
the observed values of :math:`Y_{new}` with frequency of *at least* :math:`(1-\alpha)`.

..
    Within the conformal prediction framework, the inequality above holds for any model,
    any data distribution :math:`\mathbb{P}_{XY}` and any finite sample sizes.

Usually, the conformal prediction method uses a point-predictor model :math:`\widehat{f}`
and turns it into the set predictor :math:`C_\alpha`
via a calibration procedure.
Within the conformal prediction framework,
the inequality above holds for any model,
any data distribution :math:`\mathbb{P}_{XY}` and any training set sample size, under the following sufficient assumptions for split conformal prediction:

- *Exchangeability*. The data :math:`(X_1,Y_1),\dots, (X_n, Y_n), (X_{new}, Y_{new})` form an exchangeable sequence (this is a milder assumption than the data being i.i.d.).
- *Independence of train and calibration data.* The data for the model training is independent from the data for the model calibration.

It is noteworthy that the coverage probability is marginalized over :math:`X`.
Therefore, the CP algorithm is likely to achieve the coverage rate of :math:`1-\alpha`
by under-covering conditionally to some specific regions in the space of :math:`X` and over-covering in other regions.

Conformal prediction can act as a *post-processing procedure* to attain rigorous probability coverages,
as it can "conformalize" any existing predictor during or after training (black box predictors),
yielding marginally valid prediction sets.

In this page, we present the most common conformal prediction methods of the
literature used on regression and classification models. We also refer to
Angelopoulos and Bates :cite:`angelopoulos2023` for a hands-on introduction to conformal prediction
and awesome conformal prediction `github <https://github.com/valeman/awesome-conformal-prediction>`_ for additional resources.

In the following, let :math:`D = {(X_i, Y_i)}_{i=1}^n \sim P_{XY}`
be the training data and :math:`\alpha \in (0, 1)` the significance level (target maximum error rate).

Conformal Regression
--------------------

Split (inductive) Conformal
***************************
.. _theory splitcp:

See :class:`~deel.puncc.regression.SplitConformalRegression` and the :doc:`getting_started` example.

The split (also called inductive) conformal prediction :cite:`papadopoulos2002` :cite:`lei2018` requires a hold-out calibration
dataset: the dataset :math:`D` is split into a proper training set
:math:`D_{train}=\big\lbrace(X_i,Y_i), i=1,\dots,n_{train}\big\rbrace`
and an independent calibration dataset :math:`D_{calib}=\big\lbrace(X_i,Y_i),i=1,\dots,n_{calib}\big\rbrace`.
The purpose of the calibration dataset is
to estimate prediction errors and use them to build the prediction interval for a new sample :math:`X_{new}`.

Given a prediction model :math:`\widehat{f}` trained on :math:`D_{train}`, the algorithm is summarized in the following:

#. Choose a nonconformity score :math:`s`, and define the error :math:`R` over a sample :math:`(X,Y)` as :math:`R = s(\widehat{f}(X),Y)`. For example, one can pick the absolute deviation :math:`R = |\widehat{f}(X)-Y|`.
#. Compute the nonconformity scores on the calibration dataset: :math:`\mathcal{R} = \{R_i\}_{}`, where :math:`R_i=s(\widehat{f}(X_i), Y_i)` for :math:`i=1,\dots,n_{calib}`.
#. Compute the error margin :math:`\delta_{\alpha}` as the :math:`(1-\alpha)(1 + 1/n_{calib})`-th empirical quantile of :math:`\mathcal{R}`.
#. Build the prediction interval as

.. math::

    \widehat{C}_{\alpha}(X_{new}) = \Big[ \widehat{f}(X_{new}) - \delta_{\alpha} \,,\, \widehat{f}(X_{new}) + \delta_{\alpha} \Big].

Note that this procedure yields a constant-width prediction interval centered on the point estimate :math:`\widehat{f}(X_{new})`.

In the literature, the split conformal procedure has been combined with different nonconformity scores,
which produced several methods. Some of them are presented hereafter.


Locally Adaptive Conformal Regression
#####################################
.. _theory lacp:

:class:`~deel.puncc.regression.LocallyAdaptiveCP` :cite:`papadopoulos2008` relies on scaled nonconformity scores:

.. math::

    R_i = \frac{|\widehat{f}(X_i) - Y_i|}{\widehat{\sigma}(X_i)},

where :math:`\widehat{\sigma}(X_i)` is a measure of dispersion of the nonconformity scores at :math:`X_i`.
Usually, :math:`\widehat{\sigma}` is trained to estimate the absolute prediction
error :math:`|\widehat{f}(X)-Y|` given :math:`X=x`. The prediction interval is again
centered on :math:`\widehat{f}(X_{new})` but the margins are scaled w.r.t the estimated local variability at :math:`Y | X = X_{new}`:

.. math::

    \widehat{C}_{\alpha}(X_{new})=
    \Big[ \widehat{f}(X_{new}) - \widehat{\sigma}(X_{new})\, \delta_{\alpha} \,,\, \widehat{f}(X_{new}) + \widehat{\sigma}(X_{new}) \, \delta_{\alpha} \Big].

The prediction intervals are therefore of variable width, which is more adaptive to heteroskedasticity and
usually improve the conditional coverage. The price is the higher computational cost due to fitting two functions
:math:`\widehat{f}` and :math:`\widehat{\sigma}`, on the proper training set.


Leverage-Weighted Conformal Regression
######################################
.. _theory lwcp:

:class:`~deel.puncc.regression.LeverageWeightedCP` relies on the geometry of the covariates instead of learning an additional dispersion model :cite:`fadnavis2026`.
After splitting the data into a proper training set and a calibration set, the features are standardized using the training-set statistics and the same transformation is applied to the calibration and test points.
The leverage score of a sample :math:`x` is defined as the squared sample Mahalanobis distance from the training centroid, scaled by :math:`1/|D_{train}|`:

.. math::

    h(x) = x^\top (X^\top X)^{-1} x,

where :math:`X` denotes the standardized training covariates.
Equivalently, if :math:`X=U\Sigma V^\top` is the thin singular value decomposition of :math:`X`, then:

.. math::

    h(x) = \left\lVert \Sigma^{-1}V^\top x \right\rVert_2^2.

Given a user-defined weighting function :math:`w`, the calibration nonconformity scores are:

.. math::

    R_i = |\widehat{f}(X_i) - Y_i| \; w\big(h(X_i)\big).

The empirical quantile :math:`\delta_{\alpha}` of these scores is then used to construct the prediction interval:

.. math::

    \widehat{C}_{\alpha}(X_{new})=
    \Big[ \widehat{f}(X_{new}) - \frac{\delta_{\alpha}}{w(h(X_{new}))} \,,\, \widehat{f}(X_{new}) + \frac{\delta_{\alpha}}{w(h(X_{new}))} \Big].

As with locally adaptive conformal regression, this yields variable-width prediction intervals.
Here, the adaptation comes from the covariate geometry: calibration residuals are reweighted according to leverage, and the interval width at inference is adjusted through the same leverage-based factor.

In practice, leverage scores are sensitive to feature scales, so consistent standardization is important.
The method also requires the number of training samples to exceed the number of features so that :math:`(X^\top X)^{-1}` is well defined.


Conformalized Quantile Regression (CQR)
#######################################
.. _theory cqr:

Split conformal prediction can be extended to `quantile predictors <https://en.wikipedia.org/wiki/Quantile_regression>`_  :math:`q(\cdot)`.
Given a nominal error rate :math:`\alpha,`
and positive error rates :math:`\alpha_{lo}`
and :math:`\alpha_{hi}`
such that :math:`\alpha_{lo}+\alpha_{hi}=\alpha,`
we denote by :math:`\widehat{q}_{\alpha_{lo}}` and
:math:`\widehat{q}_{1-\alpha_{hi}}`
the predictors of the :math:`\alpha_{lo}` *-th* and :math:`(1-\alpha_{hi})` *-th* quantiles of :math:`Y | X.`
The quantile predictors are trained on :math:`D_{train}`
and calibrated on :math:`D_{calib}`
by using the following nonconformity score:

.. math::

    R_i^{} = \text{max}\{ \widehat{q}_{\alpha_{lo}}(X_i) - Y_i, Y_i - \widehat{q}_{1 - \alpha_{hi}}(X_i)\},

For example, if we set :math:`\alpha = 0.1`, we would fit two predictors :math:`\widehat{q}_{0.05}(\cdot)` and :math:`\widehat{q}_{0.95}(\cdot)` on training data :math:`D_{train}` and compute the scores on :math:`D_{calibration}`.


.. note::

    It is common to split evenly :math:`\alpha` as: :math:`\alpha_{lo} = \alpha_{hi}= \frac{\alpha}{2}`, but users are free to do otherwise.

The procedure, implemented by :class:`~deel.puncc.regression.CQR` :cite:`romano2019`, yields the following prediction interval:

.. math::

    \widehat{C}_{\alpha}(X_{new}) = \Big[ \widehat{q}_{\alpha_{lo}}(X_{new}) - \delta_{\alpha} \,,\, \widehat{q}_{1 - \alpha_{hi}}(X_{new}) + \delta_{\alpha} \Big].

When data are exchangeable, the correction margin :math:`\delta_{\alpha}` guarantees finite-sample marginal coverage for the quantile predictions, and this holds also for misspecified (i.e. "bad") predictors.

If the fitted :math:`\widehat{q}_{\alpha_{lo}}` and :math:`\widehat{q}_{1-\alpha_{hi}}` approximate (empirically) well  the conditional distribution :math:`Y | X` of the data, we will get a small margin :math:`\delta_{\alpha}`: this means that on average, the prediction errors on the :math:`D_{calib}` were small.

Also, if the base predictors have strong theoretical properties, our CP procedure inherits these properties of :math:`\widehat{q}_{}(\cdot)`.
We could have an asymptotically, conditionally accurate predictor and also have a theoretically valid, distribution-free guarantee on the marginal coverage!


..
    Weighted Split Conformal
    ########################
    .. _theory weightedcp:


Cross-validation+ (CV+), Jackknife+
************************************
.. _theory cvplus:

The `leave-one-out (LOO) and the k-fold cross-validation <https://en.wikipedia.org/wiki/Cross-validation_(statistics)>`_ are well known schemes used to estimate regression residuals on out-of-sample data.
As shown below, one first splits the data into K partitions and then *holds out* a partition at a time to compute errors (nonconformity scores, in our case).
Following this principle, :cite:`barber2021` introduced the LOO *jackknife+* (JP) and the k-fold *Cross-validation+* (CV+).
With these methods, one does *not need* a dedicated calibration set. See
:meth:`~deel.puncc.core.cross_conformal.CVPlusRegressor.fit` and :doc:`guide`.

.. image:: source/img/k-fold-scheme.png
   :width: 600
   :align: center

|

The CV+ algorithm goes as follows.
Let :math:`n = |D_{train}|`, and let :math:`D_{train}` be partitioned disjointly into the sets :math:`S_1, S_2, \dots, S_K`.
Each training point :math:`(X_i,Y_i) \in D_{train}` belongs to one partition, noted as :math:`S_{k(i)}`.

At training, we fit and store in memory :math:`K` models, referred to as :math:`\widehat{f}_{-S_{K}}` to indicate that it was fitted using all data points *except* those in partition :math:`S_{K}`.
Then, the conformalization step boils down to computing, for each :math:`(X_i,Y_i) \in D_{train}`, the score:

.. math::
    R_i^{CV} = | Y_i - \widehat{f}_{-S_{k(i)}}(X_i)|, i=1, \dots, n

If :math:`K = n`, we obtain the *Jackknife+*, **leave-one-out** version of the algorithm.


**Inference**

.. Let :math:`(X_{new}, Y_{new})` be a test point, where :math:`Y_{new}` is not observable at inference time.

The lower and upper bounds of the prediction interval are given by:

    #. Compute :math:`\bar{R}_{L} = \{ \widehat{f}_{-S_{k(i)}}(X_{new}) - R_i^{CV} \}_{i=1}^{n}`
    #. :math:`\widehat{L}_{\alpha}(X_{new}) = \lfloor \alpha (n+1) \rfloor`-th smallest value in :math:`\bar{R}_{L}` (lower bound)
    #. Compute :math:`\bar{R}_{U} = \{ \widehat{f}_{-S_{k(i)}}(X_{new}) + R_i^{CV} \}_{i=1}^{n}`
    #. :math:`\widehat{U}_{\alpha}(X_{new}) = \lceil (1-\alpha) (n+1) \rceil`-th smallest value in :math:`\bar{R}_{U}` (upper bound)


.. math::

    \widehat{C}_{\alpha}(X_{new}) = \Big[ \widehat{L}_{\alpha}(X_{new}), \widehat{U}_{\alpha}(X_{new}) \Big].


Ensemble Batch Prediction Intervals (EnbPI)
*******************************************
.. _theory enbpi:


Introduced in :cite:`xu2021`,
the EnbPI algorithm builds prediction intervals
for time series data of the form
:math:`Y_t = f(X_t) + \epsilon_t`,
where :math:`\epsilon_t` are identically distributed,
but not necessarily independent.
Given a training dataset :math:`D=\lbrace (X_i, Y_i) \rbrace_{i=1}^n`
and a test set :math:`D_{test} = \lbrace (X_t,Y_t) \rbrace_{t=n+1}^{n_{test}}`,
the EnbPI algorithm aims at constructing prediction sets
for each test point :math:`X_t`.
As with the CV+ or Jackknife+ methods,
the EnbPI algorithm does not require a held-out calibration set,
as it uses a bootstrap algorithm instead.
Let :math:`\mathcal{A}` be a training algorithm
(i.e. an algorithm that maps a dataset to a predictor),
and :math:`\phi` an aggregation function
that aggregates different individual models together,
e.g. via a simple average, a bagging or an ensembling method.
The algorithm EnbPI is performed in three stages:

**Training**
    #. Sample :math:`B` bootstrap datasets :math:`S_b`, for :math:`b=1,\dots, B` with replacement from :math:`D`.
    #. Train :math:`B` bootstrap models :math:`\widehat{f}^b = \mathcal{A}(S_b)`.

**Calibration**
    #. Compute the predictions on each training sample :math:`X_i\in D`. Only the models :math:`\widehat{f}^b` where :math:`X_i\not\in S_b` are used in the aggregation: :math:`\widehat{f}_{-i}(X_i):=\phi\big( \lbrace \widehat{f}^b(X_i) | X_i\not\in S_b\rbrace\big)`.
    #. Store the **signed** residuals :math:`R_i=Y_i-\widehat{f}_{-i}(X_i)` in chronological order.

**Inference**

:meth:`~deel.puncc.regression.EnbPIRegressor.predict` aggregates the ensemble
predictions to obtain :math:`\hat y_t`. Let :math:`Q_t` denote the empirical
quantile function of the current residual window. Search a grid of
:math:`\beta\in[0,\alpha]` for the narrowest interval

.. math::

    \widehat{C}_{\alpha}(X_t) = \big[ \hat y_t + Q_t(\beta),
        \hat y_t + Q_t(1-\alpha+\beta) \big].

Prediction leaves the window unchanged. When the targets become available,
:meth:`~deel.puncc.regression.EnbPIRegressor.update` appends the new residuals
:math:`Y_t-\hat y_t` and retains the most recent :math:`n` observations.

.. note::

    The EnbPI algorithm does not provide an exact probabilistic guarantee as the previous CP methods do.
    The guarantee provided by the EnbPI algorithm is only approximate,
    and holds under additional assumptions on the error process
    :math:`\epsilon_t`. However, it does not require the data to be exchangeable.


Conformal Classification
------------------------

Least Ambiguous Set-Valued Classifiers (LAC)
********************************************
.. _theory lac:

As for the Split Conformal Regression algorithm,
the LAC algorithm introduced in :cite:`sadinle2019`
requires us to split the dataset :math:`D` into a proper training set :math:`D_{train}`
and an independent calibration set :math:`D_{calib}`.
A classifier :math:`\widehat{\pi}` is trained
using the proper training set :math:`D_{train}` only.
We assume that the output of the classifier is given by the softmax scores for the different classes.
I.e. for each input :math:`x`,
the output :math:`\widehat{\pi}(x)=(\widehat{\pi}_1(x),\dots,\widehat{\pi}_K(x))`
is a probability vector and :math:`k=1,\dots, K`
represent the possible different classes in the classification task.

In order to construct the prediction sets :math:`\widehat{C}_\alpha`,
the LAC algorithm works in two stages:

**Calibration**
    #. For each example :math:`X_i` in the calibration dataset, compute the error :math:`R_i=1-\widehat{\pi}_{Y_i}(X_i)`, i.e. 1 minus the softmax output of the ground truth class.
    #. store all errors in a vector :math:`\mathcal{R}`.

**Inference**
    #. Compute the probability threshold :math:`\delta_{\alpha}` as the :math:`(1-\alpha)(1 + 1/n_{calib})`-th empirical quantile of :math:`\mathcal{R}`.
    #. The prediction set for a test point :math:`X_{new}` is defined as

    .. math::
        \widehat{C}_{\alpha}(X_{new})=\big\lbrace
        k \, | \, \widehat{\pi}_{k}(X_{new})\geq 1 - \delta_\alpha
        \big\rbrace\,.

Adaptive Prediction Sets (APS)
*******************************************
.. _theory aps:

Unlike LAC, :class:`~deel.puncc.classification.APS` ranks labels by decreasing
probability, breaking ties randomly :cite:`romano2020`. Write :math:`p_{(r)}`
for the probability at rank :math:`r` (starting at 1). The randomized score is

.. math::
    :label: aps-score

    R_r = \sum_{j<r} p_{(j)} + U p_{(r)}, \qquad U\sim\mathrm{Uniform}(0,1).

Draw one independent uniform per observation, shared across its candidate labels.
Calibrate on the scores of the true labels. For :math:`n` calibration examples,
take the ascending order statistic at rank :math:`\lceil(n+1)(1-\alpha)\rceil`,
using infinity for rank :math:`n+1`. At prediction time include every label
whose score is at or below this threshold. When many true labels have zero
probability, the threshold can reach 1 and APS can return every label.

Regularized Adaptive Prediction Sets (RAPS)
*******************************************
.. _theory raps:

:class:`~deel.puncc.classification.RAPS` penalizes low-ranked labels
:cite:`angelopoulos2020`. Add the penalty to :eq:`aps-score` both when
calibrating and when constructing a set:

.. math::
    :label: raps-score

    R_r^{\mathrm{RAPS}} = R_r + \lambda\max(r-k_{\mathrm{reg}},0).

For both methods, ``rand=False`` calibrates with the full mass of the true
label. The conservative prediction rule also keeps the first label whose
penalized cumulative mass strictly exceeds the threshold, if one exists.
Ties in predicted probabilities are still broken randomly.


Classwise Conformal Prediction
******************************
.. _theory classwise:

Standard conformal methods like LAC provide **marginal coverage** guarantees:

.. math::

    \mathbb{P} \Big\{ Y \in \widehat{C}_{\alpha}(X) \Big\} \geq 1 - \alpha.

This means that, on average across all classes, the true label is contained in the prediction set
with probability at least :math:`1-\alpha`. However, this marginal guarantee does not ensure
that each class is covered equally well. Some classes might be over-covered while others are under-covered.

**Classwise conformal prediction** aims to achieve **class-conditional coverage**:

.. math::

    \mathbb{P} \Big\{ Y \in \widehat{C}_{\alpha}(X) \, | \, Y = k \Big\} \geq 1 - \alpha \quad \forall k \in \{1, \dots, K\}.

This is achieved by computing separate quantiles for each class during calibration,
rather than a single global quantile.

The classwise LAC algorithm works as follows:

**Calibration**
    #. For each example :math:`X_i` in the calibration dataset with true label :math:`Y_i = k`,
       compute the LAC score :math:`R_i = 1 - \widehat{\pi}_{Y_i}(X_i)` and assign it to class :math:`k`.
    #. For each class :math:`k`, store all scores from samples belonging to that class in :math:`\mathcal{R}_k`.

**Inference**
    #. For each class :math:`k`, compute the class-specific threshold :math:`\delta_{\alpha,k}` as the
       :math:`(1-\alpha)(1 + 1/n_k)`-th empirical quantile of :math:`\mathcal{R}_k`,
       where :math:`n_k` is the number of calibration samples in class :math:`k`.
    #. The prediction set for a test point :math:`X_{new}` is defined as

    .. math::
        \widehat{C}_{\alpha}(X_{new})=\big\lbrace
        k \, | \, \widehat{\pi}_{k}(X_{new})\geq 1 - \delta_{\alpha,k}
        \big\rbrace\,.

For more details on classwise conformal prediction, see :cite:`vovk2012`.


Conformal Anomaly Detection
---------------------------
.. _theory cad:

Conformal prediction can be extended to handle anomaly detection, allowing us to identify data points that do not conform to the "normal" (or nominal) distribution of a dataset (see section 4.4 of :cite:`angelopoulos2023`). The goal is to assign a statistical guarantee to the anomaly detector, ensuring that it controls the **false positive rate**.

To detect anomalies, we start with a model that assigns an anomaly score :math:`s(X)` to each data point. Higher scores indicate a higher likelihood of being an outlier.

Assume we have a calibration dataset :math:`D_{calib} = \{X_i\}_{i=1}^{n_{calib}}` consisting of nominal (non-anomalous) examples. The conformal anomaly detection algorithm proceeds as follows:

**Calibration**
    #. For each example :math:`X_i` in the calibration dataset, we compute the nonconformity score as the anomaly score provided by the model, i.e. :math:`R_i = s(X_i)`.
    #. Store all nonconformity scores in a vector :math:`\mathcal{R}`.

**Inference**

    #. Compute the anomaly score threshold :math:`\delta_{\alpha}` as the :math:`(1-\alpha)(1 + 1/n_{calib})`-th empirical quantile of :math:`\mathcal{R}`.
    #. For a new test point :math:`X_{new}`, the conformalized anomaly detector classifies it as:

        .. math::

            \widehat{C}_{\alpha} = \begin{cases}
            \text{Normal} & \text{if } s(X_{new}) \leq \delta_{\alpha} \\
            \text{Anomaly} & \text{if } s(X_{new}) > \delta_{\alpha}
            \end{cases}

Conformal anomaly detection provides an error control guarantee, meaning that under the assumption of exchangeability, the probability of a false positive (labeling a nominal instance as an anomaly) is bounded by :math:`\alpha`.


Conformal Object Detection
--------------------------
.. _theory splitboxwise:

Conformal prediction can be extended to object detection tasks, where the goal is to predict the bounding boxes of objects in an image with a probabilistic guarantee :cite:`degrancey2022`.

:class:`~deel.puncc.od.SplitBoxWise` calibrates coordinates in the order
:math:`(x_{\min},y_{\min},x_{\max},y_{\max})`. For additive extensions, set
:math:`s=(1,1,-1,-1)`. The score for coordinate :math:`j` of a matched pair is
:math:`R_i^j=s_j(\widehat Y_i^j-Y_i^j)`. This sign convention lets the same
upper-quantile rule handle both corners.

By default, :func:`~deel.puncc.corrections.bonferroni` assigns error level
:math:`\alpha/4` to each coordinate. With the corresponding split conformal
thresholds :math:`\delta^j`, the outer box has coordinates

.. math::

    C^j_{\mathrm{outer}}=\widehat Y_{new}^j-s_j\delta^j.

Under exchangeability of matched pairs, the probability of containing the true
box is at least :math:`1-\alpha`. This does not account for missed detections.
See :doc:`puncc_conformal_object_detection` for Hungarian matching and
image-level alternatives.

References
----------

.. bibliography::
   :style: plain
