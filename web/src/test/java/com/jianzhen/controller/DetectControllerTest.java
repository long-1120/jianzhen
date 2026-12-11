package com.jianzhen.controller;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.jianzhen.client.InferClient;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.web.client.HttpClientErrorException;
import org.springframework.web.client.ResourceAccessException;

import java.nio.charset.StandardCharsets;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.content;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/**
 * DetectController 的行为约定：原样透传推理结果、区分"没传文件 / 推理服务不可用 / 推理服务报错"。
 *
 * 这三条对应三种完全不同的用户提示，混在一起前端就不知道该显示什么。
 */
@ExtendWith(MockitoExtension.class)
class DetectControllerTest {

    @Mock
    private InferClient inferClient;

    private MockMvc mockMvc;

    @BeforeEach
    void setUp() {
        mockMvc = MockMvcBuilders
                .standaloneSetup(new DetectController(inferClient, new ObjectMapper()))
                .build();
    }

    private static MockMultipartFile image() {
        return new MockMultipartFile("file", "photo.jpg", "image/jpeg", new byte[]{1, 2, 3});
    }

    @Test
    void detect_without_file_returns_400() throws Exception {
        mockMvc.perform(multipart("/api/detect"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.detail").value("未接收到文件"));
    }

    @Test
    void detect_with_empty_file_returns_400() throws Exception {
        MockMultipartFile empty =
                new MockMultipartFile("file", "photo.jpg", "image/jpeg", new byte[0]);

        mockMvc.perform(multipart("/api/detect").file(empty))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.detail").value("未接收到文件"));
    }

    @Test
    void detect_passes_through_inference_result() throws Exception {
        String payload = "{\"verdict\":\"fake\",\"confidence\":0.93,\"mode\":\"real\"}";
        when(inferClient.detect(any())).thenReturn(payload);

        mockMvc.perform(multipart("/api/detect").file(image()))
                .andExpect(status().isOk())
                .andExpect(content().contentTypeCompatibleWith(MediaType.APPLICATION_JSON))
                .andExpect(content().string(payload));
    }

    @Test
    void detect_returns_502_when_inference_service_is_down() throws Exception {
        when(inferClient.detect(any()))
                .thenThrow(new ResourceAccessException("connection refused"));

        mockMvc.perform(multipart("/api/detect").file(image()))
                .andExpect(status().isBadGateway())
                .andExpect(jsonPath("$.detail").value("推理服务不可用，请确认 AI 服务已启动"));
    }

    @Test
    void detect_passes_through_error_status_and_body() throws Exception {
        when(inferClient.detect(any())).thenThrow(new HttpClientErrorException(
                HttpStatus.BAD_REQUEST,
                "Bad Request",
                "{\"detail\":\"不支持的图片格式\"}".getBytes(StandardCharsets.UTF_8),
                StandardCharsets.UTF_8));

        mockMvc.perform(multipart("/api/detect").file(image()))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.detail").value("不支持的图片格式"));
    }

    @Test
    void health_reports_ai_down_when_client_returns_null() throws Exception {
        when(inferClient.health()).thenReturn(null);

        mockMvc.perform(get("/api/health"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.web").value("ok"))
                .andExpect(jsonPath("$.ai").value("down"))
                .andExpect(jsonPath("$.ai_mode").doesNotExist());
    }

    @Test
    void health_reports_ai_mode() throws Exception {
        when(inferClient.health()).thenReturn("{\"status\":\"ok\",\"mode\":\"mock\"}");

        mockMvc.perform(get("/api/health"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.ai").value("ok"))
                .andExpect(jsonPath("$.ai_mode").value("mock"));
    }

    @Test
    void health_reports_down_on_unparsable_body() throws Exception {
        when(inferClient.health()).thenReturn("这不是 JSON");

        mockMvc.perform(get("/api/health"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.ai").value("down"));
    }
}
