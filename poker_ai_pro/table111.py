"""Replayable nine-seat simulation. Only Public objects cross the policy boundary."""
import argparse
from dataclasses import asdict, dataclass, field
import json
from random import Random

from .g54.poker_math.cards import DECK, validate_cards
from .g54.poker_math.ledger import STREETS, blind_unit, seat_number
from .seat_rules import CLOCKWISE_SEATS, blind_seats, positions_by_seat, rotate_after

SEATS = tuple(range(1,10))


def _validate(seed, hand, button, bb):
    if type(seed) is not int or type(hand) is not int or hand<0:
        raise ValueError("Expected an integer seed and nonnegative hand number")
    seat_number(button)
    blind_unit(bb)


@dataclass(frozen=True, slots=True)
class Public:
    seat: int
    hand: tuple[str,str]
    board: tuple[str,...]
    street: str
    position: str
    button: int
    bb: int
    ante: int


@dataclass(frozen=True, slots=True)
class Deal:
    seed: int
    hand: int
    button: int
    bb: int
    holes: tuple = field(repr=False)
    board: tuple = field(repr=False)

    def __post_init__(self):
        _validate(self.seed,self.hand,self.button,self.bb)
        if (type(self.holes) is not tuple or len(self.holes)!=9 or
                any(type(h) is not tuple or len(h)!=2 for h in self.holes) or
                type(self.board) is not tuple or len(self.board)!=5):
            raise ValueError("Expected nine fixed hands and a complete board")
        validate_cards(sum(self.holes,())+self.board)

    @property
    def sb_seat(self):
        return blind_seats(self.button,SEATS)[0]

    @property
    def bb_seat(self):
        return blind_seats(self.button,SEATS)[1]

    @property
    def ante(self):
        return self.bb//2

    @property
    def positions(self):
        positions = positions_by_seat(self.button,SEATS)
        return tuple(positions[s] for s in SEATS)

    @property
    def forced(self):
        """Total chips posted including antes, indexed by seat minus one."""
        sb,bb = self.sb_seat,self.bb_seat
        return tuple(self.ante+(self.ante if s==sb else self.bb if s==bb else 0) for s in SEATS)

    def view(self,seat,street):
        i = seat_number(seat)-1
        count = (0,3,4,5)[STREETS.index(street)]
        return Public(seat,self.holes[i],self.board[:count],street,self.positions[i],
                      self.button,self.bb,self.ante)


def deal(seed, hand=0, *, bb=6, button=1):
    """Hand zero starts at button. Deal two rounds from SB and burn per street."""
    _validate(seed,hand,button,bb)
    dealer = CLOCKWISE_SEATS[(CLOCKWISE_SEATS.index(button)+hand)%9]
    deck = list(DECK)
    Random(f"table111/{seed}/{hand}").shuffle(deck)
    holes = [None]*9
    for i,seat in enumerate(rotate_after(CLOCKWISE_SEATS,dealer)):
        holes[seat-1] = (deck[i],deck[i+9])
    return Deal(seed,hand,dealer,bb,tuple(holes),tuple(deck[19:22]+[deck[23],deck[25]]))


def main():
    p = argparse.ArgumentParser(description="Offline nine-seat deal. Seat numbers run clockwise 1,9,...,2.")
    p.add_argument("--seed",type=int,default=111)
    p.add_argument("--hand",type=int,default=0,help="zero-based hand index")
    p.add_argument("--bb",type=int,choices=(4,6),default=6)
    p.add_argument("--button",type=int,choices=SEATS,default=1,help="first button")
    p.add_argument("--seat",type=int,choices=SEATS,default=1)
    p.add_argument("--street",choices=STREETS,default="preflop")
    args = p.parse_args()
    if args.hand<0:
        p.error("hand must be nonnegative")
    d = deal(args.seed,args.hand,bb=args.bb,button=args.button)
    print(json.dumps(dict(seed=d.seed,index=d.hand,first_button=args.button,
                          sb_seat=d.sb_seat,bb_seat=d.bb_seat,forced=d.forced,
                          positions=d.positions,view=asdict(d.view(args.seat,args.street)))))


if __name__=="__main__":
    main()
