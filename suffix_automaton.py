
from dataclasses import dataclass, field


@dataclass(slots=True)
class State:

    length: int = 0
    link: int = -1

    transitions: dict[str, int] = field(
        default_factory=dict
    )


class SuffixAutomaton:

    def __init__(self, text: str = ""):

        self.states = [State()]
        self.last = 0
        self.clone_count = 0

        for char in text:
            self.extend(char)

    def extend(self, char: str) -> None:

        if len(char) != 1:
            raise ValueError("Expected one character")

        states = self.states

        current = len(states)

        states.append(
            State(length=states[self.last].length + 1)
        )

        p = self.last

        while p != -1 and char not in states[p].transitions:

            states[p].transitions[char] = current
            p = states[p].link

        if p == -1:

            states[current].link = 0

        else:

            q = states[p].transitions[char]

            if states[p].length + 1 == states[q].length:

                states[current].link = q

            else:

                clone = len(states)

                states.append(
                    State(
                        length=states[p].length + 1,
                        link=states[q].link,
                        transitions=states[q].transitions.copy(),
                    )
                )

                self.clone_count += 1

                while (
                    p != -1
                    and states[p].transitions.get(char) == q
                ):

                    states[p].transitions[char] = clone
                    p = states[p].link

                states[q].link = clone
                states[current].link = clone

        self.last = current

    def contains(self, pattern: str) -> bool:

        if not pattern:
            return False

        state = 0

        for char in pattern:

            next_state = self.states[
                state
            ].transitions.get(char)

            if next_state is None:
                return False

            state = next_state

        return True

    def distinct_substrings(self) -> int:

        return sum(
            state.length
            - self.states[state.link].length
            for state in self.states[1:]
        )


class SuffixAutomatonIndex:

    SEPARATOR = "\x00"

    def __init__(
        self,
        descriptions: dict[int, str],
    ):

        self.automata = {}

        for product_id, description in descriptions.items():

            text = description.casefold()

            if self.SEPARATOR in text:
                raise ValueError("Reserved separator")

            self.automata[product_id] = (
                SuffixAutomaton(text)
            )

    @property
    def state_count(self) -> int:

        return sum(
            len(automaton.states)
            for automaton in self.automata.values()
        )

    @property
    def transition_count(self) -> int:

        return sum(
            len(state.transitions)
            for automaton in self.automata.values()
            for state in automaton.states
        )

    @property
    def clone_count(self) -> int:

        return sum(
            automaton.clone_count
            for automaton in self.automata.values()
        )

    def search(self, pattern: str) -> list[int]:

        pattern = pattern.casefold()

        if not pattern or self.SEPARATOR in pattern:
            return []

        return sorted(
            product_id
            for product_id, automaton
            in self.automata.items()
            if automaton.contains(pattern)
        )
