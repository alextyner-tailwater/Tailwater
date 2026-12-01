Your account and credits
========================

Tailwater predicts Hamiltonians on a hosted service at ``https://api.tailwater.io``. To use it you need an account.

Getting an account
------------------

Contact the Tailwater team to request an account. You will receive a username and a password. Keep the password
safe: it is shown only once.

Saving your credentials
-----------------------

Save your credentials once, and every script on this computer can use them:

.. code-block:: python

   import tailwater as tw
   tw.Client.save_credentials("your-username", "your-password")

This writes ``~/.config/tailwater/credentials.json``, readable only by you. Alternatively, set the environment
variables ``TAILWATER_USER`` and ``TAILWATER_PASSWORD``, or pass ``user=`` and ``password=`` when you create a
:class:`~tailwater.Client`.

Credits
-------

Each Hamiltonian the service predicts uses **one credit**. Everything else is free: analyses run on your own
computer, checking your balance costs nothing, and results are cached.

.. code-block:: python

   client = tw.Client()
   print(client.credits())          # your remaining balance

**Caching.** The package stores every Hamiltonian it receives, keyed by the structure and the settings. Asking for
the same structure again returns the stored copy without contacting the service. Equivalent inputs, for example
the same crystal with atoms written in a different periodic image, share one cache entry.

**Checking the cost first.** Workflows that compute many structures (supercell scans, Born charges, electron–phonon
coupling) can tell you how many credits they will need before they start:

.. code-block:: python

   structures = [...]                       # a list of structures
   print(client.cost(structures))           # {'total': 12, 'unique': 12, 'cached': 4, 'new': 8}

Many of these workflows also accept ``dry_run=True``, which prints the plan and spends nothing.

Models
------

The service offers more than one model. The current **Tailwater** model is the default and the one we recommend.
The previous model, **V4.0**, remains available so you can reproduce earlier results.

.. code-block:: python

   for m in tw.list_models():
       print(m.display, "-", m.summary)

   client_v4 = tw.Client(model="V4.0")      # use the previous model

Fine-tuned results (see :doc:`guide_finetuning`) belong to the model they were made with.

Next: :doc:`quickstart`.
