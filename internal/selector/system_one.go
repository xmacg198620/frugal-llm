package selector

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"frugal-llm/internal/config"
	"frugal-llm/internal/logger"
)

// SystemOneRequest represents the wire request to a System One / Jev / Kev endpoint.
type SystemOneRequest struct {
	Model     string                       `json:"model,omitempty"`
	State     string                       `json:"state"`
	Questions map[string]SystemOneQuestion `json:"questions"`
}

// SystemOneQuestion defines a Choice, Noul, or Score question within the System One protocol.
type SystemOneQuestion struct {
	Type         string   `json:"type"` // "choice", "noul", or "score"
	Instructions string   `json:"instructions,omitempty"`
	Criteria     any      `json:"criteria,omitempty"` // map[string]string for choice, []string for score
	Options      []string `json:"options,omitempty"`  // alternative array for choice
	Min          *int     `json:"min,omitempty"`      // for numeric score
	Max          *int     `json:"max,omitempty"`      // for numeric score
}

// SystemOneResponse represents the wire response from a System One endpoint.
type SystemOneResponse struct {
	Model     string                     `json:"model,omitempty"`
	Answers   map[string]SystemOneAnswer `json:"answers"`
	Usage     map[string]int             `json:"usage,omitempty"`
	LatencyMs float64                    `json:"latency_ms,omitempty"`
}

// SystemOneAnswer contains the typed result and calibrated probabilities.
type SystemOneAnswer struct {
	Type          string             `json:"type"`
	Choice        string             `json:"choice,omitempty"` // for choice
	Noul          *float64           `json:"noul,omitempty"`   // for noul (0.0 - 1.0)
	Score         *float64           `json:"score,omitempty"`  // for score
	Confidence    float64            `json:"confidence,omitempty"`
	Probabilities map[string]float64 `json:"probabilities,omitempty"`
	Legend        map[string]string  `json:"legend,omitempty"`
}

// classifyWithSystemOne evaluates prompt state with candidate criteria using the System One wire protocol.
func (s *DynamicSelector) classifyWithSystemOne(ctx context.Context, cfg config.SystemOneClassifierConfig, prompt string) (string, error) {
	_, criteria := s.buildDecisionCandidates()
	if len(criteria) == 0 {
		return "", fmt.Errorf("no candidate models available for System One classification")
	}

	reqBody := SystemOneRequest{
		Model: cfg.Model,
		State: prompt,
		Questions: map[string]SystemOneQuestion{
			"route": {
				Type:         "choice",
				Instructions: resolveDecisionInstructions(cfg),
				Criteria:     criteria,
			},
		},
	}

	targetURL := resolveDecisionEndpoint(cfg, "https://api.typesafe.ai/v1", "/systemone")
	logger.Debugf("[Classifier:SystemOne] POST %s (Model: %s, Candidates: %d, State length: %d)", targetURL, cfg.Model, len(criteria), len(prompt))

	headers := map[string]string{}
	if apiKey := strings.TrimSpace(cfg.APIKey); apiKey != "" {
		headers["Authorization"] = fmt.Sprintf("Bearer %s", apiKey)
	}

	respBytes, err := s.postDecisionJSON(ctx, "System One", targetURL, cfg.TimeoutMS, headers, reqBody)
	if err != nil {
		return "", err
	}

	var sysOneResp SystemOneResponse
	if err := json.Unmarshal(respBytes, &sysOneResp); err != nil {
		return "", fmt.Errorf("failed to unmarshal System One response: %w", err)
	}

	routeAnswer, ok := sysOneResp.Answers["route"]
	if !ok {
		// Fallback: search for any choice answer
		for _, ans := range sysOneResp.Answers {
			if ans.Choice != "" {
				routeAnswer = ans
				ok = true
				break
			}
		}
	}

	if !ok || routeAnswer.Choice == "" {
		return "", fmt.Errorf("System One response contains no choice answer")
	}

	confidence := routeAnswer.Confidence
	if confidence == 0 && len(routeAnswer.Probabilities) > 0 {
		confidence = routeAnswer.Probabilities[routeAnswer.Choice]
	}

	return s.resolveDecisionChoice("System One", routeAnswer.Choice, confidence, cfg.ConfidenceThreshold)
}
