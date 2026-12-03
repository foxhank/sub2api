package handler

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	middleware2 "github.com/Wei-Shaw/sub2api/internal/server/middleware"
	"github.com/Wei-Shaw/sub2api/internal/service"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

// Scenario: an anthropic group served by an openai account with mixed
// scheduling enabled must advertise that account's mapping keys so clients can
// discover them, while a plain openai account stays hidden.
func TestGatewayModels_AnthropicGroupAdvertisesOpenAIMixedSchedulingMappings(t *testing.T) {
	gin.SetMode(gin.TestMode)

	groupID := int64(2)
	h := newGatewayModelsHandlerForTest(
		&gatewayModelsAccountRepoStub{
			byGroup: map[int64][]service.Account{
				groupID: {
					{
						ID:       1,
						Platform: service.PlatformAnthropic,
						Type:     service.AccountTypeAPIKey,
						Credentials: map[string]any{
							"model_mapping": map[string]any{
								"claude-sonnet-4-5": "glm-5.3-flash",
							},
						},
					},
					{
						ID:       2,
						Platform: service.PlatformOpenAI,
						Type:     service.AccountTypeAPIKey,
						Extra:    map[string]any{"mixed_scheduling": true},
						Credentials: map[string]any{
							"model_mapping": map[string]any{
								"deepseek-v4.1-flash-pro": "deepseek/deepseek-v4.1-flash-1017-free",
							},
						},
					},
					{
						ID:       3,
						Platform: service.PlatformOpenAI,
						Type:     service.AccountTypeAPIKey,
						Credentials: map[string]any{
							"model_mapping": map[string]any{
								"gpt-5.6": "gpt-5.6",
							},
						},
					},
				},
			},
		},
	)

	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	c.Set(string(middleware2.ContextKeyAPIKey), &service.APIKey{
		Group: &service.Group{
			ID:       groupID,
			Platform: service.PlatformAnthropic,
		},
	})

	h.Models(c)

	require.Equal(t, http.StatusOK, rec.Code)

	var got gatewayModelsResponseForTest
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &got))
	require.Equal(t, []string{"claude-sonnet-4-5", "deepseek-v4.1-flash-pro"}, modelIDsForTest(got.Data))
}
