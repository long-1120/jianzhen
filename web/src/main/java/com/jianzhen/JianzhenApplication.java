package com.jianzhen;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/**
 * Web 业务服务启动类。
 * 页面与业务接口监听 8080，推理请求转发至 Python 服务（默认 8001）。
 */
@SpringBootApplication
public class JianzhenApplication {

    public static void main(String[] args) {
        SpringApplication.run(JianzhenApplication.class, args);
    }
}
