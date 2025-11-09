# state/pipeline_state.py

class PipelineState:
    """Hold global pipeline state such as loaded dataframe."""

    def __init__(self):
        self.data = None

pipeline_state = PipelineState()
