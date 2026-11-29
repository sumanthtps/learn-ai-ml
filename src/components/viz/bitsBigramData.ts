export const BITS_BIGRAM_CORPUS: string[] = [
  "all of a sudden i notice three guys standing on the sidewalk",
  "i notice the bus standing on the corner",
  "three guys walk on the sidewalk",
  "all of a sudden the bus stops"
];

export const BITS_BIGRAM_TABLE: [string, [string, number][]][] = [["<s>", [["all", 2], ["i", 1], ["three", 1]]], ["all", [["of", 2]]], ["of", [["a", 2]]], ["a", [["sudden", 2]]], ["sudden", [["i", 1], ["the", 1]]], ["i", [["notice", 2]]], ["notice", [["three", 1], ["the", 1]]], ["three", [["guys", 2]]], ["guys", [["standing", 1], ["walk", 1]]], ["standing", [["on", 2]]], ["on", [["the", 3]]], ["the", [["sidewalk", 2], ["bus", 2], ["corner", 1]]], ["sidewalk", [["</s>", 2]]], ["bus", [["standing", 1], ["stops", 1]]], ["corner", [["</s>", 1]]], ["walk", [["on", 1]]], ["stops", [["</s>", 1]]]];
