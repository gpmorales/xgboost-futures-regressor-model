from dataclasses import dataclass

@dataclass
class ContractChainLink:
  """One contract's span in a continuous series, plus the correction its prices need.

  `start_date` and `end_date` are inclusive `YYYY-MM-DD` bounds. Consecutive slices are
  contiguous and never overlap, so every day in the requested range belongs to exactly
  one contract.

  `price_offset` is SUBTRACTED from that contract's prices. It is positive, accumulates
  across every earlier switch, and is 0 for the oldest contract, which keeps its real
  prices. See CAVEATS.md #2.
  """
  start_date: str
  end_date: str
  price_offset: float