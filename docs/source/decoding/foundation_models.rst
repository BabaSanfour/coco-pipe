.. _decoding-foundation-models:

=================
Foundation Models
=================


``coco_pipe.decoding`` integrates pretrained neural-network backbones for
EEG/MEG decoding (implemented in ``coco_pipe.decoding.foundation_models``)
directly into the ``Experiment`` workflow, configured through
``coco_pipe.decoding.configs`` just like classical estimators. Foundation
models can be used in three modes:

1. **Frozen embedding extraction**: extract features from a fixed backbone,
   then decode with a classical scikit-learn estimator.
2. **Frozen backbone + trainable head**: fine-tune only the output head.
3. **Full fine-tuning**: update all backbone parameters (LoRA, QLoRA, or full).

All modes enter through ``Experiment.run(...)`` and are compatible with the
outer CV loop, meaning the foundation model is fit/embedded inside the
training partition of each fold.

---

1. Embedding Extraction (Frozen Backbone)
-----------------------------------------

The simplest foundation model workflow: freeze the backbone and use it as a
fixed feature extractor. A classical scikit-learn model decodes from the
extracted embeddings.

.. code-block:: python

   from coco_pipe.decoding.configs import (
       ExperimentConfig, CVConfig,
       FoundationEmbeddingModelConfig,
       FrozenBackboneDecoderConfig,
       ClassicalModelConfig,
   )

   ch_names = epochs.ch_names  # the channels of your epochs, in order

   config = ExperimentConfig(
       task="classification",
       models={
           "labram_probe": FrozenBackboneDecoderConfig(
               backbone=FoundationEmbeddingModelConfig(
                   backend="braindecode",
                   model_key="labram",
                   sfreq=epochs.info["sfreq"], # sampling rate of the epochs
                   ch_names=ch_names,        # their channel names, in order
                   pooling="mean",
                   cache_embeddings=True,    # in memory, reused across folds
               ),
               head=ClassicalModelConfig(
                   estimator="LogisticRegression",
                   params={"max_iter": 1000},
               ),
           )
       },
       metrics=["balanced_accuracy"],
       cv=CVConfig(strategy="stratified_group_kfold", n_splits=5, group_key="Subject"),
   )

   result = Experiment(config).run(X_epochs, y, sample_metadata=meta)

1.1 Embedding Cache
~~~~~~~~~~~~~~~~~~~

``cache_embeddings=True`` (the default) keeps the embeddings of a frozen
backbone in memory, by window content. A frozen backbone is a deterministic,
target-independent function of the window, so each window is embedded once and
reused across folds, and across models that share the backbone, without leakage.
The cache holds one backbone's embeddings at a time: another backbone replaces
them. ``clear_frozen_embedding_cache()`` empties it.

1.2 Supported Models & Backends
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

coco-pipe integrates the following foundation models natively, registered in
``coco_pipe.decoding._specs.ESTIMATOR_SPECS`` (browse them at runtime with
:func:`~coco_pipe.decoding.list_foundation_models`):

.. foundation-table::

1.3 Extracting Embeddings to Files
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Outside an experiment,
:class:`~coco_pipe.decoding.foundation_models.FoundationEmbeddingExtractor`
embeds a recording's windows in every view the model allows, and
:func:`~coco_pipe.io.write_recording_embeddings` writes them as a BIDS
derivative dataset (see :ref:`io`, section 3).

.. code-block:: python

   from coco_pipe.decoding import SignalMetadata
   from coco_pipe.decoding.foundation_models import FoundationEmbeddingExtractor
   from coco_pipe.io import write_recording_embeddings

   extractor = FoundationEmbeddingExtractor(
       "reve", store_tokens=True, extra_poolings=("attention",)
   )
   result = extractor.extract(
       X, signal_metadata=SignalMetadata(sfreq=sfreq, ch_names=ch_names)
   )
   write_recording_embeddings(
       {"EC": result},
       "derivatives/coco-pipe-reve",
       label="base",
       source=source,
       source_dataset="preproc",
       token_dtype="float16",
   )

For a recording the BIDS loader read,
:meth:`~coco_pipe.decoding.foundation_models.FoundationEmbeddingExtractor.extract_recording`
gives the result of each condition, its windows numbered by their epoch.
An extractor on ``device="cuda"`` refuses to be built without a GPU.
:func:`~coco_pipe.decoding.foundation_models.extract_weight_sets` runs several
extractors over one recording, typically a model's pretrained weights and random
ones of several seeds, and resamples the recording once for all of them; each
result is the one the extractor alone gives:

.. code-block:: python

   from coco_pipe.decoding.foundation_models import extract_weight_sets

   extractors = [
       FoundationEmbeddingExtractor("luna", pretrained=seed is None, seed=seed)
       for seed in (None, 0, 1)
   ]
   pretrained, seed0, seed1 = extract_weight_sets(extractors, recording)

The result holds:

- ``window_embeddings``: one vector per window, L2-normalised unless
  ``normalize_embeddings=False``;
- ``token_embeddings``: the backbone's tokens, with ``store_tokens=True``;
- ``channel_embeddings`` and ``patch_embeddings``: the tokens averaged over
  time patches or over channels, for models whose tokens have both axes
  (CBraMod, REVE and LaBraM); never normalised;
- ``extra_window_embeddings``: the window vectors of each of
  ``extra_poolings``, pooled from the same forward pass, such as REVE's
  attention read-out. The writer puts them in a window file of their own
  label, here ``baseAttention``.

**Random weights.** ``pretrained=False`` with an integer ``seed`` keeps the
checkpoint's architecture and draws new weights from the seed; when the
backend builds LoRA adapters or a head, they are drawn from the same seed. One
seed always gives the same network. Constant initial values (LayerNorm scales,
zero biases) and values the architecture fixes are the same for every seed.
REVE defines no initialisation of its own, so its weights follow transformers'
default (normal, std 0.02), and its position bank stays the checkpoint's.
QLoRA, which quantizes pretrained weights, is refused. The files' settings
record ``Weights`` and ``Seed``, and the writer labels them by the seed, e.g.
``baseRandom0`` for ``label="base"``.

---

2. Neural Fine-Tuning (LoRA / QLoRA)
------------------------------------

.. code-block:: python

   from coco_pipe.decoding.configs import (
       NeuralFineTuneConfig, LoRAConfig, DeviceConfig, CheckpointConfig
   )

   ch_names = epochs.ch_names  # the channels of your epochs, in order

   config = ExperimentConfig(
       task="classification",
       models={
           "reve_qlora": NeuralFineTuneConfig(
               backend="hugging_face",
               model_key="reve",
               sfreq=epochs.info["sfreq"],
               ch_names=ch_names,
               train_mode="qlora",
               lora=LoRAConfig(r=16, alpha=32, dropout=0.05),
               device=DeviceConfig(device="auto"),
               checkpoints=CheckpointConfig(output_dir="checkpoints"),
           )
       },
       metrics=["balanced_accuracy"],
       cv=CVConfig(strategy="stratified_group_kfold", n_splits=5, group_key="Subject"),
   )

A random-weights baseline fine-tunes the same architecture from random weights
(see **Random weights** above): pass them through ``backend_kwargs``, e.g.
``NeuralFineTuneConfig(..., backend_kwargs={"pretrained": False, "seed": 0})``.
QLoRA refuses it.

2.1 Training Modes
~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Mode
     - Description
   * - ``"full"``
     - Update all backbone parameters. Highest capacity; requires most memory.
   * - ``"lora"``
     - Low-Rank Adaptation. Trains small rank-decomposed matrices injected into
       transformer attention. Memory-efficient.
   * - ``"qlora"``
     - Quantized LoRA. Backbone quantized to 4-bit for inference; LoRA adapters
       trained in higher precision. Most memory-efficient option.

2.2 LoRA Configuration
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Parameter
     - Description
   * - ``r``
     - Rank of the LoRA decomposition. Higher rank → more parameters. Default 16.
   * - ``alpha``
     - Scaling factor. ``alpha / r`` scales the LoRA output. Default 32.
   * - ``dropout``
     - Dropout on LoRA layers. Default 0.0.

2.3 Regularisation and Fine-Tuned Embeddings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``TrainerConfig`` sets the dropout of the backbone, and the weight decay of the
head apart from that of the backbone. ``None`` keeps the model's own. Like
``lr``, each can be tuned with a grid such as
``grids={"model": {"trainer__backbone_dropout": [0.1, 0.3]}}``.

.. code-block:: python

   NeuralFineTuneConfig(
       ...,
       trainer=TrainerConfig(
           backbone_dropout=0.2,    # every dropout outside the head
           weight_decay=0.01,
           head_weight_decay=0.1,   # AdamW weight decay of the head alone
       ),
   )

``backbone_dropout`` reaches every dropout module of the backbone, attention
dropouts included, and the attention dropout that torch's
``MultiheadAttention`` (CBraMod, LUNA) keeps as a number. Stochastic depth is
left as it is. REVE has no dropout and refuses it.

On CUDA, ``TrainerConfig(precision=...)`` selects the numeric precision
(``"fp32"``, ``"tf32"``, or ``"bf16"``; default ``"fp32"``), scoped to each
training and inference pass and restoring modified CUDA flags on exit:
``"fp32"`` disables CUDA matmul TF32 while leaving ``cudnn.allow_tf32``
untouched at PyTorch's default, ``"tf32"`` enables TF32 matmuls and cuDNN
operations, and ``"bf16"`` runs forward passes under ``bfloat16`` autocast
(with TF32 for residual float32 operations) while keeping losses and the
optimizer in ``fp32``. ``precision`` applies only on CUDA (CPU and MPS are
unaffected); pre-Ampere CUDA GPUs emulate ``bfloat16`` slowly rather than
raising an error. Because PyTorch's TF32 flags are process-wide CUDA state,
concurrent training threads in the same process should not mix precision modes.

With ``ExperimentConfig(keep_test_embeddings=True)``, each outer fold keeps the
embeddings of its test windows, from its fine-tuned weights
(``FoundationClassifier.transform``), with its predictions;
``result.get_embeddings(model)`` returns them with their fold, sample id and
group. Each window's embedding comes from the one fold that held it out, so
none comes from a model trained on it; folds fit separate models, so
embeddings of different folds lie in different spaces.

2.4 Continued Pretraining
~~~~~~~~~~~~~~~~~~~~~~~~~

``continue_pretraining`` goes on with the self-supervised pretraining of
CBraMod, LUNA or REVE on unlabelled windows, then the weights it saves are
loaded in place of the checkpoint's with ``backend_kwargs={"checkpoint_dir":
...}``, for embedding extraction and for every train mode but ``qlora``.

.. code-block:: python

   from coco_pipe.decoding.foundation_models import continue_pretraining

   info = continue_pretraining(
       "cbramod", X, ch_names, sfreq,   # X: (window, channel, time), µV
       output_dir="pretrained/cbramod",
       epochs=10, lr=1e-4, batch_size=64,
       groups=recording_ids,            # held-out windows from held-out recordings
       device="cuda",
   )
   FoundationEmbeddingModelConfig(
       model_key="cbramod", ...,
       backend_kwargs={"checkpoint_dir": "pretrained/cbramod"},
   )

The model is loaded and its input prepared as for embedding extraction, so
the input matches its authors' pretraining. Each model keeps its own
objective, and ``mask_ratio`` defaults to its authors' share of masked tokens:

- **CBraMod**: patches masked with probability 0.5 and the MSE of their
  reconstruction by ``proj_out``, as in the authors' ``pretrain_trainer.py``.
- **LUNA**: half the patches of each window masked, the smooth L1 loss on
  them plus 0.05 times that on the other patches, plus 0.8 times the
  query-specialization loss, as in ``tasks/pretrain_task_LUNA.py`` and
  ``config/experiment/LUNA_pretrain.yaml`` of pulp-bio/BioFoundation.
- **REVE**: an approximation. Its decoder and pretraining code are not
  released, so a new two-layer decoder is trained with the encoder, in a
  masked autoencoder on 55 % of the tokens with the L1 loss, as in the paper,
  but with tokens masked at random rather than in spatio-temporal blocks,
  without channel dropout and without the secondary loss on the pooled token.

Training uses AdamW, a linear warmup then a cosine decay by step, gradients
clipped to a norm of 1, and bfloat16 autocast on CUDA. After each epoch the
reconstruction loss on the training windows and on the held-out windows is
logged, and ``output_dir`` receives ``encoder.pt`` and ``pretraining.json``
(settings, base revision, losses). A checkpoint loads only into the model and
revision it continues.

Continued weights are derived models under the licence of their checkpoint.
LUNA's (CC BY-ND 4.0) must not be redistributed. REVE's may be, only under the
REVE Responsible Use License. CBraMod's are BSD-3-Clause.

---

3. Diagnostic Artifacts
-----------------------

Trainable neural models expose training diagnostics via ``NeuralTrainable``
protocol methods:

.. code-block:: python

   artifacts = result.get_model_artifacts()
   # columns: Model, Fold, ArtifactKey, ArtifactValue

   # Per-fold training history
   history = result.get_model_artifacts(artifact_type="training_history")

   # Checkpoint manifest
   checkpoints = result.get_model_artifacts(artifact_type="checkpoints")

The ``NeuralTrainable`` protocol requires:

- ``get_training_history() → list[dict]``: loss/metric per epoch.
- ``get_checkpoint_manifest() → dict``: saved checkpoint paths and best epoch.
- ``get_model_card_info() → dict``: architecture and training summary.
- ``get_failure_diagnostics() → dict``: NaN detection, gradient norms.
- ``get_artifact_metadata() → dict``: aggregated artifact dictionary.

---

4. Required Dependencies
------------------------

Foundation models require optional extras:

- ``braindecode`` provider: ``pip install coco-pipe[braindecode]``
- ``huggingface`` / ``qlora`` provider: ``pip install coco-pipe[hf,peft,quant]``
- ``reve`` provider: Contact the REVE team for access.

.. code-block:: bash

   pip install coco-pipe[hf,peft,quant]  # QLoRA path
   pip install coco-pipe[braindecode]     # Braindecode backbone
