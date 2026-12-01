Low-level requests (tw_api_call)
================================

:class:`~tailwater.Client` is the recommended way to request Hamiltonians. ``tw_api_call`` is the lower-level function
it builds on; it writes the service's output files to a folder and returns their paths.

.. autofunction:: tailwater.client.tw_api_call

.. autofunction:: tailwater.client.remaining_credits

.. autofunction:: tailwater.client.tb_model
