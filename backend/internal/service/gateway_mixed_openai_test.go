//go:build unit

package service

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"
)

// openai 账号通过 mixed_scheduling 加入 anthropic 分组调度池：调度快照、
// 粘性会话、可用性诊断和模型列表都必须与 antigravity 对称，否则
// anthropic 分组中的 openai 混排账号会永远无法被选中或被误判为 404。

func newOpenAIMixedSchedulingService(accounts []Account) *GatewayService {
	repo := &mockAccountRepoForPlatform{accounts: accounts, accountsByID: map[int64]*Account{}}
	for i := range repo.accounts {
		repo.accountsByID[repo.accounts[i].ID] = &repo.accounts[i]
	}
	return &GatewayService{accountRepo: repo, cache: &mockGatewayCacheForPlatform{}, cfg: testConfig()}
}

func TestGatewayService_selectAccountWithMixedScheduling_OpenAIJoinsAnthropicPool(t *testing.T) {
	svc := newOpenAIMixedSchedulingService([]Account{
		{
			ID:          1,
			Platform:    PlatformAnthropic,
			Type:        AccountTypeAPIKey,
			Priority:    1,
			Status:      StatusActive,
			Schedulable: true,
			Credentials: map[string]any{
				"model_mapping": map[string]any{"claude-sonnet-4-5": "glm-5.3-flash"},
			},
		},
		{
			ID:          2,
			Platform:    PlatformOpenAI,
			Priority:    1,
			Status:      StatusActive,
			Schedulable: true,
			Extra:       map[string]any{"mixed_scheduling": true},
			Credentials: map[string]any{
				"model_mapping": map[string]any{"deepseek-v4.1-flash-pro": "deepseek/deepseek-v4.1-flash-1017-free"},
			},
		},
	})

	acc, err := svc.selectAccountWithMixedScheduling(context.Background(), nil, "", "deepseek-v4.1-flash-pro", nil, PlatformAnthropic)
	require.NoError(t, err)
	require.NotNil(t, acc)
	require.Equal(t, int64(2), acc.ID, "anthropic 分组中 openai 混排账号应能服务其映射键对应的模型")

	acc, err = svc.selectAccountWithMixedScheduling(context.Background(), nil, "", "claude-sonnet-4-5", nil, PlatformAnthropic)
	require.NoError(t, err)
	require.NotNil(t, acc)
	require.Equal(t, int64(1), acc.ID, "openai 混排账号的映射白名单不应放行未映射的 claude 模型")
}

func TestGatewayService_selectAccountWithMixedScheduling_OpenAIWithoutMixedExcluded(t *testing.T) {
	svc := newOpenAIMixedSchedulingService([]Account{
		{
			ID:          1,
			Platform:    PlatformAnthropic,
			Type:        AccountTypeAPIKey,
			Priority:    2,
			Status:      StatusActive,
			Schedulable: true,
			Credentials: map[string]any{
				"model_mapping": map[string]any{"deepseek-v4.1-flash-pro": "glm-5.3-flash"},
			},
		},
		{
			ID:          2,
			Platform:    PlatformOpenAI,
			Priority:    1,
			Status:      StatusActive,
			Schedulable: true,
			Credentials: map[string]any{
				"model_mapping": map[string]any{"deepseek-v4.1-flash-pro": "deepseek/deepseek-v4.1-flash-1017-free"},
			},
		},
	})

	acc, err := svc.selectAccountWithMixedScheduling(context.Background(), nil, "", "deepseek-v4.1-flash-pro", nil, PlatformAnthropic)
	require.NoError(t, err)
	require.NotNil(t, acc)
	require.Equal(t, int64(1), acc.ID, "未开启 mixed_scheduling 的 openai 账号不得进入 anthropic 调度池")
}

func TestGatewayService_selectAccountWithMixedScheduling_OpenAIStickySessionHit(t *testing.T) {
	svc := newOpenAIMixedSchedulingService([]Account{
		{
			ID:          1,
			Platform:    PlatformAnthropic,
			Type:        AccountTypeAPIKey,
			Priority:    1,
			Status:      StatusActive,
			Schedulable: true,
			Credentials: map[string]any{
				"model_mapping": map[string]any{"claude-sonnet-4-5": "glm-5.3-flash"},
			},
		},
		{
			ID:          2,
			Platform:    PlatformOpenAI,
			Priority:    1,
			Status:      StatusActive,
			Schedulable: true,
			Extra:       map[string]any{"mixed_scheduling": true},
			Credentials: map[string]any{
				"model_mapping": map[string]any{"deepseek-v4.1-flash-pro": "deepseek/deepseek-v4.1-flash-1017-free"},
			},
		},
	})
	cache := svc.cache.(*mockGatewayCacheForPlatform)
	cache.sessionBindings = map[string]int64{"session-openai": 2}

	acc, err := svc.selectAccountWithMixedScheduling(context.Background(), nil, "session-openai", "deepseek-v4.1-flash-pro", nil, PlatformAnthropic)
	require.NoError(t, err)
	require.NotNil(t, acc)
	require.Equal(t, int64(2), acc.ID, "粘性会话绑定的 openai 混排账号应被接受")
}

func TestGatewayService_selectAccountWithMixedScheduling_OpenAIStickyWithoutMixedCleared(t *testing.T) {
	svc := newOpenAIMixedSchedulingService([]Account{
		{
			ID:          1,
			Platform:    PlatformAnthropic,
			Type:        AccountTypeAPIKey,
			Priority:    2,
			Status:      StatusActive,
			Schedulable: true,
			Credentials: map[string]any{
				"model_mapping": map[string]any{"deepseek-v4.1-flash-pro": "glm-5.3-flash"},
			},
		},
		{
			ID:          2,
			Platform:    PlatformOpenAI,
			Priority:    1,
			Status:      StatusActive,
			Schedulable: true,
			Credentials: map[string]any{
				"model_mapping": map[string]any{"deepseek-v4.1-flash-pro": "deepseek/deepseek-v4.1-flash-1017-free"},
			},
		},
	})
	cache := svc.cache.(*mockGatewayCacheForPlatform)
	cache.sessionBindings = map[string]int64{"session-openai": 2}

	acc, err := svc.selectAccountWithMixedScheduling(context.Background(), nil, "session-openai", "deepseek-v4.1-flash-pro", nil, PlatformAnthropic)
	require.NoError(t, err)
	require.NotNil(t, acc)
	require.Equal(t, int64(1), acc.ID, "粘性绑定的 openai 账号未开启混排时应回落到普通调度")
}

func TestDiagnoseModelAvailabilityForPlatform_OpenAIMixedAccountOnAnthropicGroup(t *testing.T) {
	svc := newOpenAIMixedSchedulingService([]Account{
		{
			ID:          2,
			Platform:    PlatformOpenAI,
			Status:      StatusActive,
			Schedulable: true,
			Extra:       map[string]any{"mixed_scheduling": true},
			Credentials: map[string]any{
				"model_mapping": map[string]any{"deepseek-v4.1-flash-pro": "deepseek/deepseek-v4.1-flash-1017-free"},
			},
		},
	})

	diag := svc.DiagnoseModelAvailabilityForPlatform(context.Background(), nil, "deepseek-v4.1-flash-pro", PlatformAnthropic)
	require.True(t, diag.HasAccountsInPool)
	require.True(t, diag.HasModelSupport, "openai 混排账号支持该模型时不得误判为 model_not_found")
}

func TestDiagnoseModelAvailabilityForPlatform_OpenAIWithoutMixedIgnoredOnAnthropicGroup(t *testing.T) {
	svc := newOpenAIMixedSchedulingService([]Account{
		{
			ID:          2,
			Platform:    PlatformOpenAI,
			Status:      StatusActive,
			Schedulable: true,
			Credentials: map[string]any{
				"model_mapping": map[string]any{"deepseek-v4.1-flash-pro": "deepseek/deepseek-v4.1-flash-1017-free"},
			},
		},
	})

	diag := svc.DiagnoseModelAvailabilityForPlatform(context.Background(), nil, "deepseek-v4.1-flash-pro", PlatformAnthropic)
	require.False(t, diag.HasAccountsInPool, "未开启混排的 openai 账号不属于 anthropic 池")
	require.False(t, diag.HasModelSupport)
}

func TestIsPlatformFilteredForSelection_MixedScheduling(t *testing.T) {
	openAIMixed := &Account{Platform: PlatformOpenAI, Extra: map[string]any{"mixed_scheduling": true}}
	openAIPlain := &Account{Platform: PlatformOpenAI}
	antigravityMixed := &Account{Platform: PlatformAntigravity, Extra: map[string]any{"mixed_scheduling": true}}
	anthropicAcc := &Account{Platform: PlatformAnthropic}

	require.False(t, isPlatformFilteredForSelection(openAIMixed, PlatformAnthropic, true), "openai 混排账号在 anthropic 组不被平台过滤")
	require.True(t, isPlatformFilteredForSelection(openAIPlain, PlatformAnthropic, true), "openai 非混排账号在 anthropic 组被平台过滤")
	require.False(t, isPlatformFilteredForSelection(antigravityMixed, PlatformAnthropic, true))
	require.False(t, isPlatformFilteredForSelection(anthropicAcc, PlatformAnthropic, true))
	require.True(t, isPlatformFilteredForSelection(openAIMixed, PlatformGemini, true), "gemini 组尚无 openai 混排桥接，仍按平台过滤")
}

func TestMixedListingRules_OpenAIOnAnthropicGroup(t *testing.T) {
	openAIMixed := &Account{Platform: PlatformOpenAI, Extra: map[string]any{"mixed_scheduling": true}}
	openAIPlain := &Account{Platform: PlatformOpenAI}
	antigravityMixed := &Account{Platform: PlatformAntigravity, Extra: map[string]any{"mixed_scheduling": true}}

	require.True(t, mixedListingAccountAllowed(PlatformAnthropic, openAIMixed))
	require.False(t, mixedListingAccountAllowed(PlatformAnthropic, openAIPlain))
	require.False(t, mixedListingAccountAllowed(PlatformAnthropic, antigravityMixed), "antigravity 不在 anthropic 列表范围（与现有行为一致）")
	require.True(t, mixedListingAccountAllowed(PlatformGemini, antigravityMixed))
	require.False(t, mixedListingAccountAllowed(PlatformGemini, openAIMixed), "gemini 组请求路径未包含 openai，列表保持排除")

	require.True(t, mixedListingModelAllowed(PlatformAnthropic, "deepseek-v4.1-flash-pro"))
	require.True(t, mixedListingModelAllowed(PlatformGemini, "gemini-3-pro-preview"))
	require.False(t, mixedListingModelAllowed(PlatformGemini, "claude-sonnet-4-5"))
}
