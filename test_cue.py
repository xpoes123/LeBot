from answerer import unit_cue
Q1 = ("Short answer question. A gas tank contains 82 liters of helium at 2.7 atmospheres of pressure. Given that the "
      "temperature of the tank is 27 degrees Celsius, then to the nearest whole gram,")
assert unit_cue(Q1 + " how much helium") == Q1
assert unit_cue(Q1[:-1]) is None                                   # unit not finished yet
assert unit_cue("Two resistors of 12 ohms are connected to a 3 ampere source. In watts, how").endswith("In watts,")
assert unit_cue("What is the power, in watts, dissipated by a 5 ohm") is None      # no numbers yet
assert unit_cue("X has mean 15 and deviation 5. To the nearest integer, what") is None   # not a unit
print("ok")
