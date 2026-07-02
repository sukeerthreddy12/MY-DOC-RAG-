import pydantic


class RAGChunkANDSrc(pydantic.BaseModel):
    """
    A class representing a chunk of text and its source.

    Attributes:
        chunks (list[str]): The chunks of text.
        source_id (str): The ID of the source of the chunk.
    """

    chunks: list[str]
    source_id: str


class RAGupsertResult(pydantic.BaseModel):
    """
    A class representing the result of an upsert operation.

    Attributes:
        ingested (int): The number of items successfully ingested.
    """

    ingested: int

class RAGSearchResult(pydantic.BaseModel):
    """
    A class representing the result of a search operation.

    Attributes:
        contexts (list[str]): The contexts retrieved from the search.
        sources (list[str]): The sources of the retrieved contexts.
    """

    contexts: list[str]
    sources: list[str]

class RAGQueryResult(pydantic.BaseModel):
    """
    A class representing the result of a query operation.

    Attributes:
        answer (str): The answer retrieved from the query.
        sources (list[str]): The sources of the retrieved answer.
    """

    answer: str
    sources: list[str]
    num_contexts: int

