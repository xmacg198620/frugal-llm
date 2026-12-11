package selector

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"frugal-llm/internal/config"
	"frugal-llm/internal/logger"
)

// GeminiDecisionsRequest represents the wire request to Google's POST /v1beta/decisions endpoint.
type GeminiDecisionsRequest struct {
	Model     string                       `json:"model,omitempty"`
	Input     string                       `json:"input"`
	Questions map[string]SystemOneQuestion `json:"questions"`
}

// GeminiDecisionsResponse represents the wire response from Google's Decisions API.
type GeminiDecisionsResponse struct {
	Answers map[string]GeminiDecisionAnswer `json:"answers"`
}

// GeminiDecisionAnswer contains a single decision result from Google's Decisions API.
type GeminiDecisionAnswer struct {
	Type          string             `json:"type,omitempty"`
	Selection     string             `json:"selection,omitempty"`
	Choice        string             `json:"choice,omitempty"` // fallback tolerance for gateway translations
	Confidence    float64            `json:"confidence,omitempty"`
	Probabilities map[string]float64 `json:"probabilities,omitempty"`
}

// classifyWithGeminiDecisions evaluates prompt input against candidate models using Google's POST /v1beta/decisions protocol.
func (s *DynamicSelector) classifyWithGeminiDecisions(ctx context.Context, cfg config.SystemOneClassifierConfig, prompt string) (string, error) {
	_, criteria := s.buildDecisionCandidates()
	if len(criteria) == 0 {
		return "", fmt.Errorf("no candidate models available for Gemini Decisions classification")
	}

	modelName := strings.TrimSpace(cfg.Model)
	if modelName == "" {
		modelName = "gemini-decision-1"
	}

	reqBody := GeminiDecisionsRequest{
		Model: modelName,
		Input: prompt,
		Questions: map[string]SystemOneQuestion{
			"route": {
				Type:         "choice",
				Instructions: resolveDecisionInstructions(cfg),
				Criteria:     criteria,
			},
		},
	}

	targetURL := resolveDecisionEndpoint(cfg, "https://generativelanguage.googleapis.com/v1beta", "/decisions")
	logger.Debugf("[Classifier:GeminiDecisions] POST %s (Model: %s, Candidates: %d, Input length: %d)", targetURL, modelName, len(criteria), len(prompt))

	headers := map[string]string{}
	if apiKey := strings.TrimSpace(cfg.APIKey); apiKey != "" {
		headers["x-goog-api-key"] = apiKey
	}

	respBytes, err := s.postDecisionJSON(ctx, "Gemini Decisions", targetURL, cfg.TimeoutMS, headers, reqBody)
	if err != nil {
		return "", err
	}

	var decResp GeminiDecisionsResponse
	if err := json.Unmarshal(respBytes, &decResp); err != nil {
		return "", fmt.Errorf("failed to unmarshal Gemini Decisions response: %w", err)
	}

	routeAnswer, ok := decResp.Answers["route"]
	selected := strings.TrimSpace(routeAnswer.Selection)
	if selected == "" {
		selected = strings.TrimSpace(routeAnswer.Choice)
	}
	if !ok || selected == "" {
		for _, ans := range decResp.Answers {
			cand := strings.TrimSpace(ans.Selection)
			if cand == "" {
				cand = strings.TrimSpace(ans.Choice)
			}
			if cand != "" {
				routeAnswer = ans
				selected = cand
				ok = true
				break
			}
		}
	}

	if !ok || selected == "" {
		return "", fmt.Errorf("Gemini Decisions response contains no selection answer")
	}

	confidence := routeAnswer.Confidence
	if confidence == 0 && len(routeAnswer.Probabilities) > 0 {
		confidence = routeAnswer.Probabilities[selected]
	}

	return s.resolveDecisionChoice("Gemini Decisions", selected, confidence, cfg.ConfidenceThreshold)
}
