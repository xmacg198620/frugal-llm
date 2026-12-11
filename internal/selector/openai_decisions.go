package selector

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"frugal-llm/internal/config"
	"frugal-llm/internal/logger"
)

// OpenAIDecisionsRequest represents the wire request to OpenAI's POST /v1/decisions endpoint.
type OpenAIDecisionsRequest struct {
	Model     string                   `json:"model,omitempty"`
	Input     string                   `json:"input"`
	Questions []OpenAIDecisionQuestion `json:"questions"`
}

// OpenAIDecisionQuestion defines a typed question in OpenAI's Decisions API.
type OpenAIDecisionQuestion struct {
	Type         string                 `json:"type"`
	Name         string                 `json:"name"`
	Instructions string                 `json:"instructions,omitempty"`
	Choices      []OpenAIDecisionChoice `json:"choices,omitempty"`
}

// OpenAIDecisionChoice defines a selectable option with its description in OpenAI's Decisions API.
type OpenAIDecisionChoice struct {
	Value       string `json:"value"`
	Description string `json:"description,omitempty"`
}

// OpenAIDecisionsResponse represents the wire response from OpenAI's Decisions API.
type OpenAIDecisionsResponse struct {
	Model   string                 `json:"model,omitempty"`
	Answers []OpenAIDecisionAnswer `json:"answers"`
}

// OpenAIDecisionAnswer contains a single decision result from OpenAI's Decisions API.
type OpenAIDecisionAnswer struct {
	Type          string                      `json:"type,omitempty"`
	Name          string                      `json:"name,omitempty"`
	Choice        string                      `json:"choice,omitempty"`
	Confidence    float64                     `json:"confidence,omitempty"`
	Probabilities []OpenAIDecisionProbability `json:"probabilities,omitempty"`
}

// OpenAIDecisionProbability represents a value/probability pair in OpenAI's Decisions API.
type OpenAIDecisionProbability struct {
	Value       string  `json:"value"`
	Probability float64 `json:"probability"`
}

// classifyWithOpenAIDecisions evaluates prompt input against candidate models using OpenAI's POST /v1/decisions protocol.
func (s *DynamicSelector) classifyWithOpenAIDecisions(ctx context.Context, cfg config.SystemOneClassifierConfig, prompt string) (string, error) {
	ordered, _ := s.buildDecisionCandidates()
	if len(ordered) == 0 {
		return "", fmt.Errorf("no candidate models available for OpenAI Decisions classification")
	}

	choices := make([]OpenAIDecisionChoice, 0, len(ordered))
	for _, c := range ordered {
		choices = append(choices, OpenAIDecisionChoice{
			Value:       c.Target,
			Description: c.Description,
		})
	}

	modelName := strings.TrimSpace(cfg.Model)
	if modelName == "" {
		modelName = "gpt-6-luna"
	}

	reqBody := OpenAIDecisionsRequest{
		Model: modelName,
		Input: prompt,
		Questions: []OpenAIDecisionQuestion{
			{
				Type:         "choice",
				Name:         "route",
				Instructions: resolveDecisionInstructions(cfg),
				Choices:      choices,
			},
		},
	}

	targetURL := resolveDecisionEndpoint(cfg, "https://api.openai.com/v1", "/decisions")
	logger.Debugf("[Classifier:OpenAIDecisions] POST %s (Model: %s, Candidates: %d, Input length: %d)", targetURL, modelName, len(choices), len(prompt))

	headers := map[string]string{}
	if apiKey := strings.TrimSpace(cfg.APIKey); apiKey != "" {
		headers["Authorization"] = fmt.Sprintf("Bearer %s", apiKey)
	}

	respBytes, err := s.postDecisionJSON(ctx, "OpenAI Decisions", targetURL, cfg.TimeoutMS, headers, reqBody)
	if err != nil {
		return "", err
	}

	var decResp OpenAIDecisionsResponse
	if err := json.Unmarshal(respBytes, &decResp); err != nil {
		return "", fmt.Errorf("failed to unmarshal OpenAI Decisions response: %w", err)
	}

	var routeAnswer OpenAIDecisionAnswer
	found := false
	for _, ans := range decResp.Answers {
		if ans.Name == "route" && ans.Choice != "" {
			routeAnswer = ans
			found = true
			break
		}
	}
	if !found {
		for _, ans := range decResp.Answers {
			if ans.Choice != "" {
				routeAnswer = ans
				found = true
				break
			}
		}
	}

	if !found || routeAnswer.Choice == "" {
		return "", fmt.Errorf("OpenAI Decisions response contains no choice answer")
	}

	confidence := routeAnswer.Confidence
	if confidence == 0 && len(routeAnswer.Probabilities) > 0 {
		for _, p := range routeAnswer.Probabilities {
			if p.Value == routeAnswer.Choice {
				confidence = p.Probability
				break
			}
		}
	}

	return s.resolveDecisionChoice("OpenAI Decisions", routeAnswer.Choice, confidence, cfg.ConfidenceThreshold)
}
