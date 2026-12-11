package selector

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"frugal-llm/internal/config"
	"frugal-llm/internal/logger"
)

type decisionCandidate struct {
	Target      string
	Description string
}

// buildDecisionCandidates builds both a deterministic ordered slice (for prompt caching stability)
// and a map of canonical "provider/model" targets to their classifier hinting descriptions.
func (s *DynamicSelector) buildDecisionCandidates() ([]decisionCandidate, map[string]string) {
	var ordered []decisionCandidate
	criteria := make(map[string]string)
	for _, group := range s.providers {
		for _, m := range group.Models {
			canonical := FormatTargetModel(group.Name, m.Name)
			desc := strings.TrimSpace(m.Description)
			if desc == "" {
				desc = fmt.Sprintf("Model %s under provider %s (cost factor: %s)", m.Name, group.Name, m.CostFactor)
			} else if m.CostFactor != "" {
				desc = fmt.Sprintf("%s (Cost: %s)", desc, m.CostFactor)
			}
			ordered = append(ordered, decisionCandidate{
				Target:      canonical,
				Description: desc,
			})
			criteria[canonical] = desc
		}
	}
	return ordered, criteria
}

// postDecisionJSON marshals payload, sends an HTTP POST to targetURL with the provided headers and timeout,
// validates a 2xx status code, and returns the raw response body.
func (s *DynamicSelector) postDecisionJSON(ctx context.Context, label string, targetURL string, timeoutMS int, headers map[string]string, payload any) ([]byte, error) {
	timeout := time.Duration(timeoutMS) * time.Millisecond
	if timeout <= 0 {
		timeout = 3 * time.Second
	}

	classCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	jsonBytes, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal %s request: %w", label, err)
	}

	httpReq, err := http.NewRequestWithContext(classCtx, "POST", targetURL, bytes.NewBuffer(jsonBytes))
	if err != nil {
		return nil, fmt.Errorf("failed to create %s HTTP request: %w", label, err)
	}

	httpReq.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		if strings.TrimSpace(v) != "" {
			httpReq.Header.Set(k, v)
		}
	}

	client := s.httpClient
	if client == nil {
		client = http.DefaultClient
	}

	resp, err := client.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("%s HTTP request failed: %w", label, err)
	}
	defer resp.Body.Close()

	respBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("failed to read %s response body: %w", label, err)
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("%s server returned HTTP %d: %s", label, resp.StatusCode, string(respBytes))
	}

	return respBytes, nil
}

// resolveDecisionChoice enforces the optional confidence threshold and maps a raw decision choice
// back to a canonical "provider/model" target via exact match or deterministic longest-prefix partial match.
func (s *DynamicSelector) resolveDecisionChoice(label string, rawChoice string, confidence float64, threshold float64) (string, error) {
	if threshold > 0 && confidence < threshold {
		return "", fmt.Errorf("%s confidence (%.2f) below threshold (%.2f)", label, confidence, threshold)
	}

	choice := strings.TrimSpace(rawChoice)
	lowerChoice := strings.ToLower(choice)

	if target, exists := s.targetsMap[lowerChoice]; exists {
		logger.Debugf("[Classifier:%s] Matched target: '%s' (Choice: '%s', Confidence: %.2f)", label, target, choice, confidence)
		return target, nil
	}

	for _, targetKey := range s.targetKeys {
		if strings.Contains(lowerChoice, targetKey) {
			canonicalTarget := s.targetsMap[targetKey]
			logger.Debugf("[Classifier:%s] Partial matched target: '%s'", label, canonicalTarget)
			return canonicalTarget, nil
		}
	}

	return "", fmt.Errorf("unrecognized %s choice target: '%s'", label, choice)
}

func resolveDecisionEndpoint(cfg config.SystemOneClassifierConfig, defaultBaseURL string, suffix string) string {
	baseURL := strings.TrimSpace(cfg.BaseURL)
	if baseURL == "" {
		baseURL = strings.TrimSpace(cfg.Endpoint)
	}
	if baseURL == "" {
		baseURL = defaultBaseURL
	}
	baseURL = strings.TrimRight(baseURL, "/")
	if !strings.HasSuffix(baseURL, suffix) {
		return baseURL + suffix
	}
	return baseURL
}

func resolveDecisionInstructions(cfg config.SystemOneClassifierConfig) string {
	instructions := strings.TrimSpace(cfg.Instructions)
	if instructions == "" {
		return "Select the most cost-effective and capable LLM model to fulfill this request."
	}
	return instructions
}
